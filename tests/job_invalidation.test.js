// Use the real handlers with isolated disk data. Re-loading the module also
// reindexes the previous files exactly as an application restart would.
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { Readable } = require("node:stream");
const { createRequire } = require("node:module");
const root = fs.mkdtempSync(path.join(os.tmpdir(),"studio-invalidation-"));
Object.assign(process.env,{APP_DATA_DIR:root,APP_SETTINGS_DIR:root,SUBTITLE_NO_LISTEN:"1",ASR_ENGINE:"faster-whisper"});
test.after(() => fs.rmSync(root,{recursive:true,force:true}));
const entry = require.resolve("../server.js");
const load = new Function("module","require","__dirname","__filename",fs.readFileSync(entry,"utf8")+
  "\nreturn {jobs,handleTranscribe,handleCorrectTranscript,handleSaveSubtitles,handleTranslateLocked,getCorrectionArtifacts,getVisibleJobs,resolveExportTarget};");
const restart = () => load({exports:{}},createRequire(entry),path.dirname(entry),entry);
const rows = [{id:1,sourceText:"出発。",translatedText:"出发。",start:"00:00:01,000",end:"00:00:02,000"}];
const write = (name,data) => {
  const file = path.join(root,name);
  fs.mkdirSync(path.dirname(file),{recursive:true});
  fs.writeFileSync(file,data);
  return file;
};
function setup(id) {
  const api = restart();
  const job = {id,sourceName:id,createdAt:new Date().toISOString(),status:"exported",
    audioPath:write("audio/"+id+".wav","wav"),
    transcriptPath:write("transcripts/"+id+".corrected.srt","1\n00:00:01,000 --> 00:00:02,000\n出発。\n"),
    rawTranscriptPath:write("transcripts/"+id+".raw.srt","old raw"),
    translationPath:write("translations/"+id+".zh-CN.srt","old translation"),
    exportPath:write("exports/"+id+".hard-subtitle.mp4","old video")};
  api.jobs.set(id,job);
  return {job,api};
}
async function send(handler,payload) {
  const req = Readable.from([Buffer.from(JSON.stringify(payload))]);
  req.headers = {"content-type":"application/json"};
  let status,body;
  await handler(req,{writeHead(n){status=n},end(s){body=JSON.parse(s)}},payload);
  assert.equal(status,200,JSON.stringify(body));
  return body;
}
const visible = (api,id) => api.getVisibleJobs().find(j => j.id===id);

test("a new transcription retires old row numbers, correction input and outputs across restarts",async t=>{
  const {api,job}=setup("1750000000004-recognize");
  const id=job.id;
  job.pendingTranslationRows=[1,5];
  job.legacySourceOnly=true;
  const crisp=require("../crisp-asr.js");
  t.mock.method(crisp,"runtimeStatus",()=>({supported:true,installed:true}));
  t.mock.method(crisp,"isModelFileComplete",()=>true);
  t.mock.method(crisp,"runCrispAsrTranscribe",async ({transcriptPath,transcriptJsonPath})=>{
    fs.writeFileSync(transcriptPath,"1\n00:00:01,000 --> 00:00:02,000\n新しい原文。\n");
    fs.writeFileSync(transcriptJsonPath,JSON.stringify({segments:[]}));
    return {};
  });
  const result=await send(api.handleTranscribe,{jobId:id,asrConfig:{language:"ja",chineseEngine:"cohere",device:"cpu",diarize:false}});
  for (const service of [api,restart()]) {
    const current=service.jobs.get(id);
    const dto=visible(service,id);
    assert.equal(current.pendingTranslationRows,undefined);
    assert.equal(current.legacySourceOnly,undefined);
    assert.equal(dto.status,"transcribed");
    assert.equal(dto.transcriptFile,result.transcriptFile);
    assert.equal(dto.translatedFile,"");
    assert.equal(dto.exportFile,"");
    assert.equal(service.resolveExportTarget({jobId:id,subtitleFile:"data/translations/"+id+".zh-CN.srt"}).subtitlePath,null);
    assert.equal(service.getCorrectionArtifacts(current.transcriptPath,current).sourcePath,current.transcriptPath);
  }
  assert.equal(fs.readFileSync(job.translationPath,"utf8"),"old translation");
  assert.equal(fs.readFileSync(job.exportPath,"utf8"),"old video");
  await send(api.handleSaveSubtitles,{jobId:id,segments:rows});
  const reopened=visible(restart(),id);
  assert.ok(reopened.translatedFile);
  assert.equal(reopened.transcriptFile,result.transcriptFile);
  assert.equal(reopened.exportFile,"");
});

test("editing or retranslating invalidates a previous burn-in even after restart",async t=>{
  t.mock.method(global,"fetch",async()=>new Response(JSON.stringify({choices:[{message:{
    content:JSON.stringify([{id:1,translatedText:"出发了。"}])}}]}),{status:200}));
  for (const op of ["save","translate"]) {
    const {api,job}=setup("1750000000004-"+op);
    const id=job.id;
    if(op==="save") await send(api.handleSaveSubtitles,{jobId:id,segments:rows});
    else await send(api.handleTranslateLocked,{jobId:id,restart:true,targetLanguage:"zh-CN",llmConfig:{
      provider:"openai-compatible",baseUrl:"http://example.invalid/v1",noApiKey:true,model:"test",autoGlossary:false}});
    for (const service of [api,restart()]) {
      const dto=visible(service,id);
      assert.equal(dto.exportFile,"",op);
      assert.ok(dto.translatedFile);
      assert.notEqual(dto.status,"exported");
      assert.equal(fs.readFileSync(job.exportPath,"utf8"),"old video");
    }
  }
});

test("a restarted correction cannot re-publish old subtitles if translation is interrupted",async()=>{
  const {api,job}=setup("1750000000004-recorrect");
  fs.writeFileSync(job.rawTranscriptPath,"1\n00:00:01,000 --> 00:00:02,000\n新しい台詞。\n");
  job.importedSubtitle=true;
  const result=await send(api.handleCorrectTranscript,{jobId:job.id,restart:true,mode:"off",llmConfig:{autoGlossary:false}});
  assert.ok(result.correctedTranscriptFile);
  const dto=visible(restart(),job.id);
  assert.equal(dto.translatedFile,"");
  assert.equal(dto.exportFile,"");
  assert.equal(dto.status,"transcribed");
  assert.equal(fs.readFileSync(job.translationPath,"utf8"),"old translation");
});
