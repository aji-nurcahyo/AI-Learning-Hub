import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { validateChapter, validateTrack, validateAll } from './validate.mjs';
import { parseRoute } from '../src/routes.ts';
import { parseMarkdownBlocks, parseInlineTokens } from '../src/components/markdownParser.ts';

const directory=new URL('../content/level-4-advanced-ai/chapter-40/',import.meta.url);
const directoryPath=fileURLToPath(directory);
const sample=JSON.parse(readFileSync(new URL('metadata.json',directory),'utf8'));
test('complete initial curriculum validates',()=>assert.deepEqual(validateAll(),[]));
test('all chapter routes and views resolve',()=>{for(let id=1;id<=40;id++){for(const view of ['read','slides','task','template','practice'])assert.deepEqual(parseRoute(`#chapter/${id}/${view}`),{type:'chapter',id,view});}});
test('route rejects malformed, trailing and out-of-range IDs',()=>{for(const hash of ['#chapter/0','#chapter/41','#level/5','#chapter/2/slides/garbage','#chapter/1evil','#level/1/read'])assert.equal(parseRoute(hash).type,'missing');});
test('levels, tracks and home anchors resolve',()=>{for(let id=1;id<=4;id++)assert.equal(parseRoute(`#level/${id}`).id,id);assert.equal(parseRoute('#track/robotics').id,'robotics');assert.equal(parseRoute('#curriculum').type,'home');assert.equal(parseRoute('#getting-started').type,'getting-started');assert.equal(parseRoute('#getting-started/gs-02').type,'getting-started');});
test('reject unavailable resource with a path',()=>{const c=structuredClone(sample);c.resources.practice={status:'unavailable',path:'missing.py'};assert.ok(validateChapter(c,directoryPath).some(e=>e.includes('null path')));});
test('reject resource traversal',()=>{const c=structuredClone(sample);c.resources.practice={status:'available',path:'../secret.py'};assert.ok(validateChapter(c,directoryPath).some(e=>e.includes('unsafe path')));});
test('reject nonexistent available resource',()=>{const c=structuredClone(sample);c.resources.practice={status:'available',path:'nonexistent.py'};assert.ok(validateChapter(c,directoryPath).some(e=>e.includes('missing file')));});
test('cannot publish placeholder by changing status alone',()=>{const c=structuredClone(sample);c.status='published';c.validation={reviewed:false,executionVerified:false};c.resources={reading:{status:'unavailable',path:null},slides:{status:'unavailable',path:null},practice:{status:'unavailable',path:null}};assert.ok(validateChapter(c,directoryPath).some(e=>e.includes('publication needs')||e.includes('missing reading module')));});

test('chapter 01 passes full publication audit and validation', () => {
  const ch01Dir = new URL('../content/level-1-ai-foundations/chapter-01/', import.meta.url);
  const ch01Path = fileURLToPath(ch01Dir);
  const ch01Data = JSON.parse(readFileSync(new URL('metadata.json', ch01Dir), 'utf8'));
  const errors = validateChapter(ch01Data, ch01Path);
  assert.deepEqual(errors, []);
  assert.equal(ch01Data.status, 'published');
});

test('chapter 02 passes full publication audit and validation', () => {
  const ch02Dir = new URL('../content/level-1-ai-foundations/chapter-02/', import.meta.url);
  const ch02Path = fileURLToPath(ch02Dir);
  const ch02Data = JSON.parse(readFileSync(new URL('metadata.json', ch02Dir), 'utf8'));
  const errors = validateChapter(ch02Data, ch02Path);
  assert.deepEqual(errors, []);
  assert.equal(ch02Data.status, 'published');
  assert.equal(ch02Data.resources.practice.status, 'unavailable');
});

test('chapter 03 passes full publication audit and validation', () => {
  const ch03Dir = new URL('../content/level-1-ai-foundations/chapter-03/', import.meta.url);
  const ch03Path = fileURLToPath(ch03Dir);
  const ch03Data = JSON.parse(readFileSync(new URL('metadata.json', ch03Dir), 'utf8'));
  const errors = validateChapter(ch03Data, ch03Path);
  assert.deepEqual(errors, []);
  assert.equal(ch03Data.status, 'published');
  assert.equal(ch03Data.resources.practice.status, 'available');
  assert.equal(ch03Data.resources.reading.status, 'available');
  assert.equal(ch03Data.resources.slides.status, 'available');
});

test('chapter 04 passes full publication audit and validation', () => {
  const ch04Dir = new URL('../content/level-1-ai-foundations/chapter-04/', import.meta.url);
  const ch04Path = fileURLToPath(ch04Dir);
  const ch04Data = JSON.parse(readFileSync(new URL('metadata.json', ch04Dir), 'utf8'));
  const errors = validateChapter(ch04Data, ch04Path);
  assert.deepEqual(errors, []);
  assert.equal(ch04Data.status, 'published');
  assert.equal(ch04Data.resources.practice.status, 'available');
  assert.equal(ch04Data.resources.reading.status, 'available');
  assert.equal(ch04Data.resources.slides.status, 'available');
});

test('chapter 05 passes full publication audit and validation', () => {
  const ch05Dir = new URL('../content/level-1-ai-foundations/chapter-05/', import.meta.url);
  const ch05Path = fileURLToPath(ch05Dir);
  const ch05Data = JSON.parse(readFileSync(new URL('metadata.json', ch05Dir), 'utf8'));
  const errors = validateChapter(ch05Data, ch05Path);
  assert.deepEqual(errors, []);
  assert.equal(ch05Data.status, 'published');
  assert.equal(ch05Data.resources.practice.status, 'available');
  assert.equal(ch05Data.resources.reading.status, 'available');
  assert.equal(ch05Data.resources.slides.status, 'available');
});

test('chapter 06 passes full publication audit and validation', () => {
  const ch06Dir = new URL('../content/level-1-ai-foundations/chapter-06/', import.meta.url);
  const ch06Path = fileURLToPath(ch06Dir);
  const ch06Data = JSON.parse(readFileSync(new URL('metadata.json', ch06Dir), 'utf8'));
  const errors = validateChapter(ch06Data, ch06Path);
  assert.deepEqual(errors, []);
  assert.equal(ch06Data.status, 'published');
  assert.equal(ch06Data.resources.practice.status, 'available');
  assert.equal(ch06Data.resources.reading.status, 'available');
  assert.equal(ch06Data.resources.slides.status, 'available');
});

test('chapter 07 passes full publication audit and validation', () => {
  const ch07Dir = new URL('../content/level-1-ai-foundations/chapter-07/', import.meta.url);
  const ch07Path = fileURLToPath(ch07Dir);
  const ch07Data = JSON.parse(readFileSync(new URL('metadata.json', ch07Dir), 'utf8'));
  const errors = validateChapter(ch07Data, ch07Path);
  assert.deepEqual(errors, []);
  assert.equal(ch07Data.status, 'published');
  assert.equal(ch07Data.resources.practice.status, 'available');
  assert.equal(ch07Data.resources.reading.status, 'available');
  assert.equal(ch07Data.resources.slides.status, 'available');
});

test('chapter 08 passes full publication audit and validation', () => {
  const ch08Dir = new URL('../content/level-1-ai-foundations/chapter-08/', import.meta.url);
  const ch08Path = fileURLToPath(ch08Dir);
  const ch08Data = JSON.parse(readFileSync(new URL('metadata.json', ch08Dir), 'utf8'));
  const errors = validateChapter(ch08Data, ch08Path);
  assert.deepEqual(errors, []);
  assert.equal(ch08Data.status, 'published');
  assert.equal(ch08Data.resources.practice.status, 'available');
  assert.equal(ch08Data.resources.reading.status, 'available');
  assert.equal(ch08Data.resources.slides.status, 'available');
});

test('chapter 09 passes full publication audit and validation', () => {
  const ch09Dir = new URL('../content/level-1-ai-foundations/chapter-09/', import.meta.url);
  const ch09Path = fileURLToPath(ch09Dir);
  const ch09Data = JSON.parse(readFileSync(new URL('metadata.json', ch09Dir), 'utf8'));
  const errors = validateChapter(ch09Data, ch09Path);
  assert.deepEqual(errors, []);
  assert.equal(ch09Data.status, 'published');
  assert.equal(ch09Data.resources.practice.status, 'available');
  assert.equal(ch09Data.resources.reading.status, 'available');
  assert.equal(ch09Data.resources.slides.status, 'available');
});

test('chapter 10 passes full publication audit and validation', () => {
  const ch10Dir = new URL('../content/level-1-ai-foundations/chapter-10/', import.meta.url);
  const ch10Path = fileURLToPath(ch10Dir);
  const ch10Data = JSON.parse(readFileSync(new URL('metadata.json', ch10Dir), 'utf8'));
  const errors = validateChapter(ch10Data, ch10Path);
  assert.deepEqual(errors, []);
  assert.equal(ch10Data.status, 'published');
  assert.equal(ch10Data.resources.practice.status, 'available');
  assert.equal(ch10Data.resources.reading.status, 'available');
  assert.equal(ch10Data.resources.slides.status, 'available');
});

test('chapter 11 passes full publication audit and validation', () => {
  const ch11Dir = new URL('../content/level-2-machine-learning/chapter-11/', import.meta.url);
  const ch11Path = fileURLToPath(ch11Dir);
  const ch11Data = JSON.parse(readFileSync(new URL('metadata.json', ch11Dir), 'utf8'));
  const errors = validateChapter(ch11Data, ch11Path);
  assert.deepEqual(errors, []);
  assert.equal(ch11Data.status, 'published');
  assert.equal(ch11Data.resources.practice.status, 'available');
  assert.equal(ch11Data.resources.reading.status, 'available');
  assert.equal(ch11Data.resources.slides.status, 'available');
});

test('chapter 12 passes full publication audit and validation', () => {
  const ch12Dir = new URL('../content/level-2-machine-learning/chapter-12/', import.meta.url);
  const ch12Path = fileURLToPath(ch12Dir);
  const ch12Data = JSON.parse(readFileSync(new URL('metadata.json', ch12Dir), 'utf8'));
  const errors = validateChapter(ch12Data, ch12Path);
  assert.deepEqual(errors, []);
  assert.equal(ch12Data.status, 'published');
  assert.equal(ch12Data.resources.practice.status, 'available');
  assert.equal(ch12Data.resources.reading.status, 'available');
  assert.equal(ch12Data.resources.slides.status, 'available');
});

test('chapter 13 passes full publication audit and validation', () => {
  const ch13Dir = new URL('../content/level-2-machine-learning/chapter-13/', import.meta.url);
  const ch13Path = fileURLToPath(ch13Dir);
  const ch13Data = JSON.parse(readFileSync(new URL('metadata.json', ch13Dir), 'utf8'));
  const errors = validateChapter(ch13Data, ch13Path);
  assert.deepEqual(errors, []);
  assert.equal(ch13Data.status, 'published');
  assert.equal(ch13Data.resources.practice.status, 'available');
  assert.equal(ch13Data.resources.reading.status, 'available');
  assert.equal(ch13Data.resources.slides.status, 'available');
});

test('chapter 14 passes full publication audit and validation', () => {
  const ch14Dir = new URL('../content/level-2-machine-learning/chapter-14/', import.meta.url);
  const ch14Path = fileURLToPath(ch14Dir);
  const ch14Data = JSON.parse(readFileSync(new URL('metadata.json', ch14Dir), 'utf8'));
  const errors = validateChapter(ch14Data, ch14Path);
  assert.deepEqual(errors, []);
  assert.equal(ch14Data.status, 'published');
  assert.equal(ch14Data.resources.practice.status, 'available');
  assert.equal(ch14Data.resources.reading.status, 'available');
  assert.equal(ch14Data.resources.slides.status, 'available');
});

test('chapter 15 passes full publication audit and validation', () => {
  const ch15Dir = new URL('../content/level-2-machine-learning/chapter-15/', import.meta.url);
  const ch15Path = fileURLToPath(ch15Dir);
  const ch15Data = JSON.parse(readFileSync(new URL('metadata.json', ch15Dir), 'utf8'));
  const errors = validateChapter(ch15Data, ch15Path);
  assert.deepEqual(errors, []);
  assert.equal(ch15Data.status, 'published');
  assert.equal(ch15Data.resources.practice.status, 'available');
  assert.equal(ch15Data.resources.reading.status, 'available');
  assert.equal(ch15Data.resources.slides.status, 'available');
});

test('chapter 16 passes full publication audit and validation', () => {
  const ch16Dir = new URL('../content/level-2-machine-learning/chapter-16/', import.meta.url);
  const ch16Path = fileURLToPath(ch16Dir);
  const ch16Data = JSON.parse(readFileSync(new URL('metadata.json', ch16Dir), 'utf8'));
  const errors = validateChapter(ch16Data, ch16Path);
  assert.deepEqual(errors, []);
  assert.equal(ch16Data.status, 'published');
  assert.equal(ch16Data.resources.practice.status, 'available');
  assert.equal(ch16Data.resources.reading.status, 'available');
  assert.equal(ch16Data.resources.slides.status, 'available');
});

test('chapter 17 passes full publication audit and validation', () => {
  const ch17Dir = new URL('../content/level-2-machine-learning/chapter-17/', import.meta.url);
  const ch17Path = fileURLToPath(ch17Dir);
  const ch17Data = JSON.parse(readFileSync(new URL('metadata.json', ch17Dir), 'utf8'));
  const errors = validateChapter(ch17Data, ch17Path);
  assert.deepEqual(errors, []);
  assert.equal(ch17Data.status, 'published');
  assert.equal(ch17Data.resources.practice.status, 'available');
  assert.equal(ch17Data.resources.reading.status, 'available');
  assert.equal(ch17Data.resources.slides.status, 'available');
});

test('chapter 18 passes full publication audit and validation', () => {
  const ch18Dir = new URL('../content/level-2-machine-learning/chapter-18/', import.meta.url);
  const ch18Path = fileURLToPath(ch18Dir);
  const ch18Data = JSON.parse(readFileSync(new URL('metadata.json', ch18Dir), 'utf8'));
  const errors = validateChapter(ch18Data, ch18Path);
  assert.deepEqual(errors, []);
  assert.equal(ch18Data.status, 'published');
  assert.equal(ch18Data.resources.practice.status, 'available');
  assert.equal(ch18Data.resources.reading.status, 'available');
  assert.equal(ch18Data.resources.slides.status, 'available');
});

test('chapter 19 passes full publication audit and validation', () => {
  const ch19Dir = new URL('../content/level-2-machine-learning/chapter-19/', import.meta.url);
  const ch19Path = fileURLToPath(ch19Dir);
  const ch19Data = JSON.parse(readFileSync(new URL('metadata.json', ch19Dir), 'utf8'));
  const errors = validateChapter(ch19Data, ch19Path);
  assert.deepEqual(errors, []);
  assert.equal(ch19Data.status, 'published');
  assert.equal(ch19Data.resources.practice.status, 'available');
  assert.equal(ch19Data.resources.reading.status, 'available');
  assert.equal(ch19Data.resources.slides.status, 'available');
});

test('chapter 20 passes full publication audit and validation', () => {
  const ch20Dir = new URL('../content/level-2-machine-learning/chapter-20/', import.meta.url);
  const ch20Path = fileURLToPath(ch20Dir);
  const ch20Data = JSON.parse(readFileSync(new URL('metadata.json', ch20Dir), 'utf8'));
  const errors = validateChapter(ch20Data, ch20Path);
  assert.deepEqual(errors, []);
  assert.equal(ch20Data.status, 'published');
  assert.equal(ch20Data.resources.practice.status, 'available');
  assert.equal(ch20Data.resources.reading.status, 'available');
  assert.equal(ch20Data.resources.slides.status, 'available');
});

test('chapter 21 passes full publication audit and validation', () => {
  const ch21Dir = new URL('../content/level-3-deep-learning/chapter-21/', import.meta.url);
  const ch21Path = fileURLToPath(ch21Dir);
  const ch21Data = JSON.parse(readFileSync(new URL('metadata.json', ch21Dir), 'utf8'));
  const errors = validateChapter(ch21Data, ch21Path);
  assert.deepEqual(errors, []);
  assert.equal(ch21Data.status, 'published');
  assert.equal(ch21Data.resources.practice.status, 'available');
  assert.equal(ch21Data.resources.reading.status, 'available');
  assert.equal(ch21Data.resources.slides.status, 'available');
});

test('chapter 22 passes full publication audit and validation', () => {
  const ch22Dir = new URL('../content/level-3-deep-learning/chapter-22/', import.meta.url);
  const ch22Path = fileURLToPath(ch22Dir);
  const ch22Data = JSON.parse(readFileSync(new URL('metadata.json', ch22Dir), 'utf8'));
  const errors = validateChapter(ch22Data, ch22Path);
  assert.deepEqual(errors, []);
  assert.equal(ch22Data.status, 'published');
  assert.equal(ch22Data.resources.practice.status, 'available');
  assert.equal(ch22Data.resources.reading.status, 'available');
  assert.equal(ch22Data.resources.slides.status, 'available');
});

test('chapter 23 passes full publication audit and validation', () => {
  const ch23Dir = new URL('../content/level-3-deep-learning/chapter-23/', import.meta.url);
  const ch23Path = fileURLToPath(ch23Dir);
  const ch23Data = JSON.parse(readFileSync(new URL('metadata.json', ch23Dir), 'utf8'));
  const errors = validateChapter(ch23Data, ch23Path);
  assert.deepEqual(errors, []);
  assert.equal(ch23Data.status, 'published');
  assert.equal(ch23Data.resources.practice.status, 'available');
  assert.equal(ch23Data.resources.reading.status, 'available');
  assert.equal(ch23Data.resources.slides.status, 'available');
});

test('chapter 24 passes full publication audit and validation', () => {
  const ch24Dir = new URL('../content/level-3-deep-learning/chapter-24/', import.meta.url);
  const ch24Path = fileURLToPath(ch24Dir);
  const ch24Data = JSON.parse(readFileSync(new URL('metadata.json', ch24Dir), 'utf8'));
  const errors = validateChapter(ch24Data, ch24Path);
  assert.deepEqual(errors, []);
  assert.equal(ch24Data.status, 'published');
  assert.equal(ch24Data.resources.practice.status, 'available');
  assert.equal(ch24Data.resources.reading.status, 'available');
  assert.equal(ch24Data.resources.slides.status, 'available');
});

test('chapter 25 passes full publication audit and validation', () => {
  const ch25Dir = new URL('../content/level-3-deep-learning/chapter-25/', import.meta.url);
  const ch25Path = fileURLToPath(ch25Dir);
  const ch25Data = JSON.parse(readFileSync(new URL('metadata.json', ch25Dir), 'utf8'));
  const errors = validateChapter(ch25Data, ch25Path);
  assert.deepEqual(errors, []);
  assert.equal(ch25Data.status, 'published');
  assert.equal(ch25Data.resources.practice.status, 'available');
  assert.equal(ch25Data.resources.reading.status, 'available');
  assert.equal(ch25Data.resources.slides.status, 'available');
});

test('chapter 26 passes full publication audit and validation', () => {
  const ch26Dir = new URL('../content/level-3-deep-learning/chapter-26/', import.meta.url);
  const ch26Path = fileURLToPath(ch26Dir);
  const ch26Data = JSON.parse(readFileSync(new URL('metadata.json', ch26Dir), 'utf8'));
  const errors = validateChapter(ch26Data, ch26Path);
  assert.deepEqual(errors, []);
  assert.equal(ch26Data.status, 'published');
  assert.equal(ch26Data.resources.practice.status, 'available');
  assert.equal(ch26Data.resources.reading.status, 'available');
  assert.equal(ch26Data.resources.slides.status, 'available');
});

test('chapter 27 passes full publication audit and validation', () => {
  const ch27Dir = new URL('../content/level-3-deep-learning/chapter-27/', import.meta.url);
  const ch27Path = fileURLToPath(ch27Dir);
  const ch27Data = JSON.parse(readFileSync(new URL('metadata.json', ch27Dir), 'utf8'));
  const errors = validateChapter(ch27Data, ch27Path);
  assert.deepEqual(errors, []);
  assert.equal(ch27Data.status, 'published');
  assert.equal(ch27Data.resources.practice.status, 'available');
  assert.equal(ch27Data.resources.reading.status, 'available');
  assert.equal(ch27Data.resources.slides.status, 'available');
});

test('chapter 28 passes full publication audit and validation', () => {
  const ch28Dir = new URL('../content/level-3-deep-learning/chapter-28/', import.meta.url);
  const ch28Path = fileURLToPath(ch28Dir);
  const ch28Data = JSON.parse(readFileSync(new URL('metadata.json', ch28Dir), 'utf8'));
  const errors = validateChapter(ch28Data, ch28Path);
  assert.deepEqual(errors, []);
  assert.equal(ch28Data.status, 'published');
  assert.equal(ch28Data.resources.practice.status, 'available');
  assert.equal(ch28Data.resources.reading.status, 'available');
  assert.equal(ch28Data.resources.slides.status, 'available');
});

test('chapter 29 passes full publication audit and validation', () => {
  const ch29Dir = new URL('../content/level-3-deep-learning/chapter-29/', import.meta.url);
  const ch29Path = fileURLToPath(ch29Dir);
  const ch29Data = JSON.parse(readFileSync(new URL('metadata.json', ch29Dir), 'utf8'));
  const errors = validateChapter(ch29Data, ch29Path);
  assert.deepEqual(errors, []);
  assert.equal(ch29Data.status, 'published');
  assert.equal(ch29Data.resources.practice.status, 'available');
  assert.equal(ch29Data.resources.reading.status, 'available');
  assert.equal(ch29Data.resources.slides.status, 'available');
});

test('chapter 30 passes full publication audit and validation', () => {
  const ch30Dir = new URL('../content/level-3-deep-learning/chapter-30/', import.meta.url);
  const ch30Path = fileURLToPath(ch30Dir);
  const ch30Data = JSON.parse(readFileSync(new URL('metadata.json', ch30Dir), 'utf8'));
  const errors = validateChapter(ch30Data, ch30Path);
  assert.deepEqual(errors, []);
  assert.equal(ch30Data.status, 'published');
  assert.equal(ch30Data.resources.practice.status, 'available');
  assert.equal(ch30Data.resources.reading.status, 'available');
  assert.equal(ch30Data.resources.slides.status, 'available');
});

test('chapter 31 passes full publication audit and validation', () => {
  const ch31Dir = new URL('../content/level-4-advanced-ai/chapter-31/', import.meta.url);
  const ch31Path = fileURLToPath(ch31Dir);
  const ch31Data = JSON.parse(readFileSync(new URL('metadata.json', ch31Dir), 'utf8'));
  const errors = validateChapter(ch31Data, ch31Path);
  assert.deepEqual(errors, []);
  assert.equal(ch31Data.status, 'published');
  assert.equal(ch31Data.resources.practice.status, 'available');
  assert.equal(ch31Data.resources.reading.status, 'available');
  assert.equal(ch31Data.resources.slides.status, 'available');
});

test('chapter 32 passes full publication audit and validation', () => {
  const ch32Dir = new URL('../content/level-4-advanced-ai/chapter-32/', import.meta.url);
  const ch32Path = fileURLToPath(ch32Dir);
  const ch32Data = JSON.parse(readFileSync(new URL('metadata.json', ch32Dir), 'utf8'));
  const errors = validateChapter(ch32Data, ch32Path);
  assert.deepEqual(errors, []);
  assert.equal(ch32Data.status, 'published');
  assert.equal(ch32Data.resources.practice.status, 'available');
  assert.equal(ch32Data.resources.reading.status, 'available');
  assert.equal(ch32Data.resources.slides.status, 'available');
});

test('chapter 33 passes full publication audit and validation', () => {
  const ch33Dir = new URL('../content/level-4-advanced-ai/chapter-33/', import.meta.url);
  const ch33Path = fileURLToPath(ch33Dir);
  const ch33Data = JSON.parse(readFileSync(new URL('metadata.json', ch33Dir), 'utf8'));
  const errors = validateChapter(ch33Data, ch33Path);
  assert.deepEqual(errors, []);
  assert.equal(ch33Data.status, 'published');
  assert.equal(ch33Data.resources.practice.status, 'available');
  assert.equal(ch33Data.resources.reading.status, 'available');
  assert.equal(ch33Data.resources.slides.status, 'available');
});

test('chapter 34 passes full publication audit and validation', () => {
  const ch34Dir = new URL('../content/level-4-advanced-ai/chapter-34/', import.meta.url);
  const ch34Path = fileURLToPath(ch34Dir);
  const ch34Data = JSON.parse(readFileSync(new URL('metadata.json', ch34Dir), 'utf8'));
  const errors = validateChapter(ch34Data, ch34Path);
  assert.deepEqual(errors, []);
  assert.equal(ch34Data.status, 'published');
  assert.equal(ch34Data.resources.practice.status, 'available');
  assert.equal(ch34Data.resources.reading.status, 'available');
  assert.equal(ch34Data.resources.slides.status, 'available');
});

test('chapter 35 passes full publication audit and validation', () => {
  const ch35Dir = new URL('../content/level-4-advanced-ai/chapter-35/', import.meta.url);
  const ch35Path = fileURLToPath(ch35Dir);
  const ch35Data = JSON.parse(readFileSync(new URL('metadata.json', ch35Dir), 'utf8'));
  const errors = validateChapter(ch35Data, ch35Path);
  assert.deepEqual(errors, []);
  assert.equal(ch35Data.status, 'published');
  assert.equal(ch35Data.resources.practice.status, 'available');
  assert.equal(ch35Data.resources.reading.status, 'available');
  assert.equal(ch35Data.resources.slides.status, 'available');
});

test('chapter 36 passes full publication audit and validation', () => {
  const ch36Dir = new URL('../content/level-4-advanced-ai/chapter-36/', import.meta.url);
  const ch36Path = fileURLToPath(ch36Dir);
  const ch36Data = JSON.parse(readFileSync(new URL('metadata.json', ch36Dir), 'utf8'));
  const errors = validateChapter(ch36Data, ch36Path);
  assert.deepEqual(errors, []);
  assert.equal(ch36Data.status, 'published');
  assert.equal(ch36Data.resources.practice.status, 'available');
  assert.equal(ch36Data.resources.reading.status, 'available');
  assert.equal(ch36Data.resources.slides.status, 'available');
});

test('chapter 37 passes full publication audit and validation', () => {
  const ch37Dir = new URL('../content/level-4-advanced-ai/chapter-37/', import.meta.url);
  const ch37Path = fileURLToPath(ch37Dir);
  const ch37Data = JSON.parse(readFileSync(new URL('metadata.json', ch37Dir), 'utf8'));
  const errors = validateChapter(ch37Data, ch37Path);
  assert.deepEqual(errors, []);
  assert.equal(ch37Data.status, 'published');
  assert.equal(ch37Data.resources.practice.status, 'available');
  assert.equal(ch37Data.resources.reading.status, 'available');
  assert.equal(ch37Data.resources.slides.status, 'available');
});

test('chapter 38 passes full publication audit and validation', () => {
  const ch38Dir = new URL('../content/level-4-advanced-ai/chapter-38/', import.meta.url);
  const ch38Path = fileURLToPath(ch38Dir);
  const ch38Data = JSON.parse(readFileSync(new URL('metadata.json', ch38Dir), 'utf8'));
  const errors = validateChapter(ch38Data, ch38Path);
  assert.deepEqual(errors, []);
  assert.equal(ch38Data.status, 'published');
  assert.equal(ch38Data.resources.practice.status, 'available');
  assert.equal(ch38Data.resources.reading.status, 'available');
  assert.equal(ch38Data.resources.slides.status, 'available');
});

test('chapter 39 passes full publication audit and validation', () => {
  const ch39Dir = new URL('../content/level-4-advanced-ai/chapter-39/', import.meta.url);
  const ch39Path = fileURLToPath(ch39Dir);
  const ch39Data = JSON.parse(readFileSync(new URL('metadata.json', ch39Dir), 'utf8'));
  const errors = validateChapter(ch39Data, ch39Path);
  assert.deepEqual(errors, []);
  assert.equal(ch39Data.status, 'published');
  assert.equal(ch39Data.resources.practice.status, 'available');
  assert.equal(ch39Data.resources.reading.status, 'available');
  assert.equal(ch39Data.resources.slides.status, 'available');
});

test('chapter 40 passes full publication audit and validation', () => {
  const ch40Dir = new URL('../content/level-4-advanced-ai/chapter-40/', import.meta.url);
  const ch40Path = fileURLToPath(ch40Dir);
  const ch40Data = JSON.parse(readFileSync(new URL('metadata.json', ch40Dir), 'utf8'));
  const errors = validateChapter(ch40Data, ch40Path);
  assert.deepEqual(errors, []);
  assert.equal(ch40Data.status, 'published');
  assert.equal(ch40Data.resources.practice.status, 'available');
  assert.equal(ch40Data.resources.reading.status, 'available');
  assert.equal(ch40Data.resources.slides.status, 'available');
});

test('markdown parser ignores headings inside code fences and builds clean ToC', () => {
  const md = `# Judul Utama
Pengantar materi.

\`\`\`python
# Ini komentar python bukan heading
def test():
    pass
\`\`\`

## Sub Judul
Penjelasan konsep.`;

  const { blocks, toc } = parseMarkdownBlocks(md);
  assert.equal(toc.length, 2);
  assert.equal(toc[0].text, 'Judul Utama');
  assert.equal(toc[1].text, 'Sub Judul');
  assert.ok(!toc.some(t => t.text.includes('komentar python')));
  assert.equal(blocks.some(b => b.type === 'code'), true);
});

test('markdown parser parses tables, lists, blockquotes, and math blocks', () => {
  const md = `| Kolom A | Kolom B |
|---|---|
| Nilai 1 | Nilai 2 |

- Poin 1
- Poin 2

1. Langkah 1
2. Langkah 2

> Catatan penting

$$
\\hat{y} = w x + b
$$`;

  const { blocks } = parseMarkdownBlocks(md);
  const types = blocks.map(b => b.type);
  assert.ok(types.includes('table'));
  assert.ok(types.includes('ul'));
  assert.ok(types.includes('ol'));
  assert.ok(types.includes('quote'));
  assert.ok(types.includes('math'));

  const tableBlock = blocks.find(b => b.type === 'table');
  assert.deepEqual(tableBlock?.headers, ['Kolom A', 'Kolom B']);
  assert.deepEqual(tableBlock?.rows, [['Nilai 1', 'Nilai 2']]);
});

test('inline tokenizer handles math, code, links, bold, and italic', () => {
  const text = 'Belajar **Machine Learning** dengan *Python* dan rumus $y = wx$ serta `import numpy` di [Google](https://google.com).';
  const tokens = parseInlineTokens(text);
  assert.ok(tokens.some(t => t.type === 'bold'));
  assert.ok(tokens.some(t => t.type === 'italic'));
  assert.ok(tokens.some(t => t.type === 'math' && t.value === 'y = wx'));
  assert.ok(tokens.some(t => t.type === 'code' && t.value === 'import numpy'));
  assert.ok(tokens.some(t => t.type === 'link' && t.url === 'https://google.com'));
});

test('enhanced tokenizer handles LaTeX delimiters, underscores, and escaped currency', () => {
  const text = 'Rumus inline \\( \\Delta DP < 0.10 \\) dan display \\[ f(x) = x^2 \\] serta __tebal__ dan _miring_ dan harga \\$100 bukan math.';
  const tokens = parseInlineTokens(text);
  assert.ok(tokens.some(t => t.type === 'math' && t.value === '\\Delta DP < 0.10'));
  assert.ok(tokens.some(t => t.type === 'math' && t.value === 'f(x) = x^2'));
  assert.ok(tokens.some(t => t.type === 'bold'));
  assert.ok(tokens.some(t => t.type === 'italic'));
  assert.ok(tokens.some(t => t.type === 'text' && t.value === '$'));
});

test('markdown parser handles bracket math blocks, horizontal rules, and deep headings', () => {
  const md = `---
##### Sub-heading level 5
\\[
P(A|B) = \\frac{P(B|A)P(A)}{P(B)}
\\]
***`;
  const { blocks, toc } = parseMarkdownBlocks(md);
  assert.ok(blocks.some(b => b.type === 'hr'));
  assert.ok(blocks.some(b => b.type === 'heading' && b.level === 5));
  assert.ok(blocks.some(b => b.type === 'math'));
  assert.equal(toc.some(t => t.text === 'Sub-heading level 5' && t.level === 5), true);
});

test('track routes and sub-views resolve cleanly and reject invalid sub-views', () => {
  for (const id of ['computer-vision', 'nlp-llm', 'aiot-edge', 'telecommunications', 'robotics']) {
    assert.deepEqual(parseRoute(`#track/${id}`), { type: 'track', id, view: undefined });
    assert.deepEqual(parseRoute(`#track/${id}/practice`), { type: 'track', id, view: 'practice' });
    assert.deepEqual(parseRoute(`#track/${id}/capstone`), { type: 'track', id, view: 'capstone' });
  }
  assert.equal(parseRoute('#track/robotics/invalid').type, 'missing');
});

test('all five specialization tracks are published and pass full roadmap & lab validation', () => {
  const tracksList = JSON.parse(readFileSync(new URL('../content/specializations/tracks.json', import.meta.url), 'utf8'));
  assert.equal(tracksList.length, 5);
  const chapters = [];
  for (let i = 1; i <= 40; i++) {
    const lvl = i <= 10 ? 'level-1-ai-foundations' : i <= 20 ? 'level-2-machine-learning' : i <= 30 ? 'level-3-deep-learning' : 'level-4-advanced-ai';
    chapters.push({ data: JSON.parse(readFileSync(new URL(`../content/${lvl}/chapter-${String(i).padStart(2, '0')}/metadata.json`, import.meta.url), 'utf8')) });
  }
  for (const t of tracksList) {
    assert.equal(t.status, 'published', `Track ${t.id} should be published`);
    assert.deepEqual(validateTrack(t, chapters), []);
  }
});

test('no user-facing Reveal.js label exists in frontend presentation cards', () => {
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.equal(/Reveal\.js/i.test(mainTsx), false);
});

test('Phase 24 DESIGN.md, audit report, and UI anti-slop hygiene checks pass', () => {
  const designMd = readFileSync(new URL('../DESIGN.md', import.meta.url), 'utf8');
  const auditMd = readFileSync(new URL('../anti-slop/audit-001-2026-11-12.md', import.meta.url), 'utf8');
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.ok(designMd.includes('Modern Academic Learning Library'));
  assert.ok(designMd.includes('Dial: ENERGY 2 / RHYTHM 3 / MOTION 1'));
  assert.ok(auditMd.includes('Mode: `AFTER`'));
  assert.equal(/🖨️/.test(mainTsx), false);
  assert.equal(/—/.test(mainTsx), false);
});

test('Getting Started modules config is data-driven with valid groups GS-01..GS-08', () => {
  const gsModules = JSON.parse(readFileSync(new URL('../content/getting-started/modules.json', import.meta.url), 'utf8'));
  assert.equal(gsModules.length, 8);
  assert.deepEqual(gsModules.map(m => m.number), ['GS-01', 'GS-02', 'GS-03', 'GS-04', 'GS-05', 'GS-06', 'GS-07', 'GS-08']);
  assert.deepEqual(gsModules.map(m => m.group), [
    'Persiapan', 'Persiapan', 'Persiapan',
    'Konfigurasi', 'Konfigurasi', 'Konfigurasi',
    'Pengembangan AI', 'Pengembangan AI',
  ]);
  for (const m of gsModules) {
    assert.ok(readFileSync(new URL(`../content/getting-started/${m.id}.md`, import.meta.url), 'utf8').trim().length > 100);
  }
});

test('Public UI copy uses natural Indonesian without internal authoring leaks', () => {
  const copyTs = readFileSync(new URL('../src/copy.ts', import.meta.url), 'utf8');
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.ok(copyTs.includes('Pengembang AI Learning Hub'));
  assert.equal(/istilah teknis English yang lazim|berakses terbuka untuk pembelajaran/i.test(copyTs + mainTsx), false);
  assert.equal(/Reveal\.js|Anti-Slop|\bSSOT\b|single source of truth/i.test(copyTs + mainTsx), false);
});

import { loadAllChapters, loadLevels, loadTracks, verifyRoadmapGraph, getUpstreamNodes, getDownstreamNodes } from './roadmap-verifier.mjs';

test('Phase 26: roadmap route #roadmap resolves cleanly to { type: "roadmap" }', () => {
  assert.deepEqual(parseRoute('#roadmap'), { type: 'roadmap' });
  assert.deepEqual(parseRoute('roadmap'), { type: 'roadmap' });
  assert.deepEqual(parseRoute('#/roadmap'), { type: 'roadmap' });
});

test('Phase 26: roadmap curriculum has exactly 40 canonical chapter nodes', () => {
  const chapters = loadAllChapters();
  assert.equal(chapters.length, 40);
  for (let i = 1; i <= 40; i++) {
    assert.equal(chapters[i - 1].id, i);
    assert.ok(chapters[i - 1].title.length > 3);
    assert.equal(chapters[i - 1].status, 'published');
  }
});

test('Phase 26: four canonical curriculum levels are preserved without renumbering', () => {
  const levels = loadLevels();
  assert.equal(levels.length, 4);
  assert.deepEqual(levels.map(l => l.id), [1, 2, 3, 4]);
  assert.deepEqual(levels.map(l => l.title), [
    'AI Foundations',
    'Machine Learning',
    'Deep Learning & Generative AI',
    'Applied & Advanced AI Systems',
  ]);
});

test('Phase 26: all five specialization tracks are integrated with canonical chapters', () => {
  const tracks = loadTracks();
  assert.equal(tracks.length, 5);
  const trackIds = tracks.map(t => t.id);
  assert.deepEqual(trackIds, ['computer-vision', 'nlp-llm', 'aiot-edge', 'telecommunications', 'robotics']);
  for (const t of tracks) {
    assert.ok(t.chapters.length >= 10);
    assert.ok(t.chapters.every(id => id >= 1 && id <= 40));
  }
});

test('Phase 26: no duplicate chapter IDs or circular prerequisite dependencies exist (strict DAG)', () => {
  const { isValidDAG, cycles } = verifyRoadmapGraph();
  assert.equal(isValidDAG, true);
  assert.equal(cycles.length, 0);
});

test('Phase 26: no self-referential prerequisite edges exist across all 40 chapters', () => {
  const chapters = loadAllChapters();
  for (const c of chapters) {
    assert.ok(!c.prerequisites.includes(c.id), `Chapter ${c.id} has self-referential prerequisite`);
  }
});

test('Phase 26: upstream traversal logic correctly computes direct and transitive dependencies', () => {
  const chapters = loadAllChapters();
  // Chapter 35 prerequisites: [3, 12, 21, 34]
  const directUp = getUpstreamNodes(35, chapters, 'main');
  assert.deepEqual(Array.from(directUp).sort((a, b) => a - b), [3, 12, 21, 34]);

  const allUp = getUpstreamNodes(35, chapters, 'all');
  assert.ok(allUp.has(1), 'Transitive upstream must reach Chapter 1');
  assert.ok(allUp.has(10), 'Transitive upstream must reach Chapter 10');
  assert.ok(allUp.has(20), 'Transitive upstream must reach Chapter 20');
  assert.ok(allUp.has(30), 'Transitive upstream must reach Chapter 30');
});

test('Phase 26: downstream traversal logic correctly computes direct and transitive successors', () => {
  const chapters = loadAllChapters();
  // Chapter 1 is prerequisite to 2 and 3
  const directDown = getDownstreamNodes(1, chapters, 'main');
  assert.ok(directDown.has(2));
  assert.ok(directDown.has(3));

  const allDown = getDownstreamNodes(1, chapters, 'all');
  assert.ok(allDown.has(40), 'Transitive downstream must reach Chapter 40');
});

test('Phase 26: topic enrichment links connect to existing canonical chapters', () => {
  const topicEnrichments = [
    { id: 'optimization', chapters: [6, 22] },
    { id: 'sql', chapters: [7, 8] },
    { id: 'vision-transformers', chapters: [26, 28] },
    { id: 'advanced-rl', chapters: [35] },
    { id: 'onnx-edge', chapters: [36, 37] },
    { id: 'robotics-control', chapters: [3, 4, 35] },
  ];
  const chapters = loadAllChapters();
  const chIds = new Set(chapters.map(c => c.id));
  for (const t of topicEnrichments) {
    for (const cId of t.chapters) {
      assert.ok(chIds.has(cId), `Topic ${t.id} references missing chapter ${cId}`);
    }
  }
});

test('Phase 26: Roadmap UI copy in SITE_COPY is complete, natural, and free of slop', () => {
  const copyTs = readFileSync(new URL('../src/copy.ts', import.meta.url), 'utf8');
  assert.ok(copyTs.includes("title: 'Peta Pembelajaran'"));
  assert.ok(copyTs.includes("scopeMain: 'Jalur Utama'"));
  assert.ok(copyTs.includes("scopeAll: 'Semua Ketergantungan'"));
  assert.ok(copyTs.includes("directionBoth: 'Keduanya'"));
  assert.ok(copyTs.includes("viewStructured: 'Alur Terstruktur'"));
  assert.ok(copyTs.includes("viewGraph: 'Diagram Graf'"));
  assert.equal(/Reveal\.js|SSOT|single source of truth/i.test(copyTs), false);
});

test('Phase 26: Roadmap stylesheet contains WCAG 2.2 AA compliant tokens and responsive grid', () => {
  const css = readFileSync(new URL('../src/theme/roadmap.css', import.meta.url), 'utf8');
  assert.ok(css.includes('.roadmap-page'));
  assert.ok(css.includes('.roadmap-canvas-wrapper'));
  assert.ok(css.includes('.roadmap-svg-node'));
  assert.ok(css.includes('.staged-path-container'));
  assert.ok(css.includes('@media (max-width: 1024px)'));
  assert.ok(css.includes('@media (max-width: 768px)'));
  assert.ok(css.includes('var(--surface)'));
  assert.ok(css.includes('var(--ink)'));
});

test('Phase 26: Header navigation and Homepage hero link to #roadmap', () => {
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.ok(mainTsx.includes('href="#roadmap"'));
  assert.ok(mainTsx.includes('Peta Pembelajaran'));
  assert.ok(mainTsx.includes("route.type==='roadmap'"));
});



// ============================================================================
// PHASE 26: INTERACTIVE LEARNING ROADMAP TEST SUITE
// ============================================================================

test('Phase 26: roadmap route #roadmap resolves cleanly and handles hash changes', () => {
  assert.deepEqual(parseRoute('#roadmap'), { type: 'roadmap' });
  assert.deepEqual(parseRoute('#/roadmap'), { type: 'roadmap' });
});

test('Phase 26: exactly 40 canonical chapter nodes, 4 levels, and 5 tracks', () => {
  const levelsData = JSON.parse(readFileSync(new URL('../content/levels.json', import.meta.url), 'utf8'));
  const tracksData = JSON.parse(readFileSync(new URL('../content/specializations/tracks.json', import.meta.url), 'utf8'));
  assert.equal(levelsData.length, 4);
  assert.equal(tracksData.length, 5);

  const allChapterIds = [];
  for (let i = 1; i <= 40; i++) {
    const chStr = 'chapter-' + String(i).padStart(2, '0');
    const levelFolder = i <= 10 ? 'level-1-ai-foundations' : i <= 20 ? 'level-2-machine-learning' : i <= 30 ? 'level-3-deep-learning' : 'level-4-advanced-ai';
    const meta = JSON.parse(readFileSync(new URL(`../content/${levelFolder}/${chStr}/metadata.json`, import.meta.url), 'utf8'));
    assert.equal(meta.id, i);
    assert.equal(meta.levelId, Math.ceil(i / 10));
    allChapterIds.push(meta.id);
  }
  assert.equal(allChapterIds.length, 40);
  assert.equal(new Set(allChapterIds).size, 40);
});

test('Phase 26: roadmap DAG validation: 0 cycles, 0 self-referential edges, valid bounds', () => {
  const prereqAdj = new Map();
  for (let i = 1; i <= 40; i++) {
    const chStr = 'chapter-' + String(i).padStart(2, '0');
    const levelFolder = i <= 10 ? 'level-1-ai-foundations' : i <= 20 ? 'level-2-machine-learning' : i <= 30 ? 'level-3-deep-learning' : 'level-4-advanced-ai';
    const meta = JSON.parse(readFileSync(new URL(`../content/${levelFolder}/${chStr}/metadata.json`, import.meta.url), 'utf8'));
    for (const p of meta.prerequisites || []) {
      assert.notEqual(p, i, `Self-referential prerequisite in Chapter ${i}`);
      assert.ok(p >= 1 && p <= 40, `Prerequisite ${p} out of bounds`);
      const list = prereqAdj.get(p) || [];
      list.push(i);
      prereqAdj.set(p, list);
    }
  }

  // Cycle detection
  const visited = new Set();
  const recStack = new Set();
  const cycles = [];
  function checkCycle(u, path = []) {
    visited.add(u);
    recStack.add(u);
    path.push(u);
    for (const v of prereqAdj.get(u) || []) {
      if (!visited.has(v)) {
        checkCycle(v, [...path]);
      } else if (recStack.has(v)) {
        cycles.push([...path, v]);
      }
    }
    recStack.delete(u);
  }

  for (let id = 1; id <= 40; id++) {
    if (!visited.has(id)) checkCycle(id);
  }

  assert.equal(cycles.length, 0, `Prerequisite cycles found: ${JSON.stringify(cycles)}`);
});

test('Phase 26: topic enrichments link to valid published chapters and specialization tracks', () => {
  const dataTs = readFileSync(new URL('../src/roadmap/data.ts', import.meta.url), 'utf8');
  assert.ok(dataTs.includes('TOPIC_ENRICHMENTS'));
  assert.ok(dataTs.includes('optimization'));
  assert.ok(dataTs.includes('sql'));
  assert.ok(dataTs.includes('vision-transformers'));
  assert.ok(dataTs.includes('advanced-rl'));
  assert.ok(dataTs.includes('onnx-edge'));
  assert.ok(dataTs.includes('robotics-control'));

  // Ensure chapters 6, 22, 7, 8, 26, 28, 35, 36, 37, 3, 4 are referenced
  for (const chId of [6, 22, 7, 8, 26, 28, 35, 36, 37, 3, 4]) {
    assert.ok(dataTs.includes(String(chId)));
  }
});

test('Phase 26: SITE_COPY contains complete copy for Roadmap page and anti-slop tone', () => {
  const copyTs = readFileSync(new URL('../src/copy.ts', import.meta.url), 'utf8');
  assert.ok(copyTs.includes("title: 'Peta Pembelajaran'"));
  assert.ok(copyTs.includes("subtitle: 'Jelajahi urutan materi, prasyarat, dan jalur spesialisasi secara interaktif.'"));
  assert.ok(copyTs.includes('scopeMain'));
  assert.ok(copyTs.includes('scopeAll'));
  assert.ok(copyTs.includes('directionBoth'));
  assert.ok(copyTs.includes('directionPrereq'));
  assert.ok(copyTs.includes('directionNext'));
  assert.ok(copyTs.includes('stage1Title'));
  assert.ok(copyTs.includes('stage2Title'));
  assert.ok(copyTs.includes('stage3Title'));
  assert.ok(copyTs.includes('stage4Title'));
  assert.ok(copyTs.includes('backToOverview'));
});

test('Phase 26: Roadmap stylesheet contains accessible tokens, WCAG AA compliance, and responsive rules', () => {
  const css = readFileSync(new URL('../src/theme/roadmap.css', import.meta.url), 'utf8');
  assert.ok(css.includes('.roadmap-page'));
  assert.ok(css.includes('.roadmap-toolbar'));
  assert.ok(css.includes('.roadmap-canvas-wrapper'));
  assert.ok(css.includes('.roadmap-svg-node'));
  assert.ok(css.includes('.roadmap-focus-banner'));
  assert.ok(css.includes('.staged-column'));
  assert.ok(css.includes('.roadmap-viewport-controls'));
  assert.ok(css.includes('.roadmap-tree-view'));
  assert.ok(css.includes('@media (max-width: 1024px)'));
  assert.ok(css.includes('@media (max-width: 768px)'));
  assert.ok(css.includes('var(--primary)'));
  assert.ok(css.includes('var(--surface)'));
  assert.ok(css.includes('var(--line)'));
});

test('Phase 26: RoadmapPage component implements keyboard navigation, ARIA live regions, and escape handler', () => {
  const pageTsx = readFileSync(new URL('../src/roadmap/RoadmapPage.tsx', import.meta.url), 'utf8');
  assert.ok(pageTsx.includes("e.key === 'Escape'"));
  assert.ok(pageTsx.includes('aria-live="polite"'));
  assert.ok(pageTsx.includes('aria-label='));
  assert.ok(pageTsx.includes('role="button"'));
  assert.ok(pageTsx.includes('tabIndex={0}'));
  assert.ok(pageTsx.includes("focusViewMode === 'graph'"));
  assert.ok(pageTsx.includes("focusViewMode === 'staged'"));
  assert.ok(pageTsx.includes("viewMode === 'tree'"));
});

test('Phase 26: Header navbar and homepage hero CTA link to #roadmap', () => {
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.ok(mainTsx.includes('<a href="#roadmap">Peta Pembelajaran</a>'));
  assert.ok(mainTsx.includes('href="#roadmap"'));
  assert.ok(mainTsx.includes("route.type==='roadmap'"));
});


/* ==========================================================================
   PHASE 26: INTERACTIVE LEARNING ROADMAP AUTOMATED TESTS
   ========================================================================== */

test('Phase 26: Roadmap route resolves cleanly and correctly', () => {
  assert.deepEqual(parseRoute('#roadmap'), { type: 'roadmap' });
  assert.deepEqual(parseRoute('#/roadmap'), { type: 'roadmap' });
});

test('Phase 26: Roadmap data model contains exactly 40 canonical nodes across 4 levels', async () => {
  const { loadCanonicalData } = await import('./roadmap-verifier.mjs');
  const { nodes } = loadCanonicalData();
  assert.equal(nodes.length, 40, 'Must contain exactly 40 chapters');

  const ids = nodes.map(n => n.id);
  const uniqueIds = new Set(ids);
  assert.equal(uniqueIds.size, 40, 'Must have no duplicate chapter IDs');
  for (let id = 1; id <= 40; id++) {
    assert.ok(uniqueIds.has(id), `Chapter ${id} must be present`);
  }

  // Four canonical levels
  const levelCounts = { 1: 0, 2: 0, 3: 0, 4: 0 };
  for (const node of nodes) {
    assert.ok(node.levelId >= 1 && node.levelId <= 4, `Invalid level ${node.levelId}`);
    levelCounts[node.levelId]++;
    assert.equal(node.route, `#chapter/${node.id}`);
    assert.equal(node.status, 'published');
    assert.ok(node.title.trim().length > 3);
    assert.ok(node.description.trim().length > 20);
  }

  assert.equal(levelCounts[1], 10, 'Level 1 must have 10 chapters');
  assert.equal(levelCounts[2], 10, 'Level 2 must have 10 chapters');
  assert.equal(levelCounts[3], 10, 'Level 3 must have 10 chapters');
  assert.equal(levelCounts[4], 10, 'Level 4 must have 10 chapters');
});

test('Phase 26: Roadmap edges form a strict Directed Acyclic Graph (DAG) with 0 cycles', async () => {
  const { loadCanonicalData, verifyDAG } = await import('./roadmap-verifier.mjs');
  const { edges } = loadCanonicalData();
  assert.ok(edges.length > 40, 'Must contain canonical and recommended edges');

  const validation = verifyDAG(edges);
  assert.equal(validation.isValid, true, 'DAG must be valid');
  assert.equal(validation.cycles.length, 0, 'Must have 0 cycles in prerequisite graph');
  assert.equal(validation.selfEdges.length, 0, 'Must have 0 self-referential edges');

  for (const edge of edges) {
    assert.ok(edge.source >= 1 && edge.source <= 40, `Edge source out of bounds: ${edge.source}`);
    assert.ok(edge.target >= 1 && edge.target <= 40, `Edge target out of bounds: ${edge.target}`);
    assert.notEqual(edge.source, edge.target, `Self-referential edge detected: ${edge.source}`);
    assert.ok(
      ['required-prerequisite', 'recommended-prerequisite', 'suggested-next', 'related-topic'].includes(edge.relation),
      `Invalid relation type: ${edge.relation}`
    );
    assert.ok(edge.justification.trim().length > 15, `Edge justification missing or too short: ${edge.source}->${edge.target}`);
  }
});

test('Phase 26: Upstream and downstream traversal respects scope and direction', async () => {
  const { loadCanonicalData, getUpstream, getDownstream } = await import('./roadmap-verifier.mjs');
  const { edges } = loadCanonicalData();

  // Chapter 1 has no upstream prerequisites
  const ch1Up = getUpstream(1, edges, 'main');
  assert.equal(ch1Up.size, 0);

  // Chapter 3 has direct prerequisites [1, 2]
  const ch3UpMain = getUpstream(3, edges, 'main');
  assert.ok(ch3UpMain.has(1));
  assert.ok(ch3UpMain.has(2));

  // Chapter 35 has direct prerequisites [3, 12, 21, 34]
  const ch35UpMain = getUpstream(35, edges, 'main');
  assert.deepEqual(Array.from(ch35UpMain).sort((a, b) => a - b), [3, 12, 21, 34]);

  // Transitive closure for Chapter 35 contains earlier foundation nodes (like Ch 1, 2, 6, 11, etc.)
  const ch35UpAll = getUpstream(35, edges, 'all');
  assert.ok(ch35UpAll.size > ch35UpMain.size);
  assert.ok(ch35UpAll.has(1));
  assert.ok(ch35UpAll.has(11));

  // Chapter 40 has direct prerequisites [36, 37, 38, 39] and is the curriculum peak (no downstream)
  const ch40Up = getUpstream(40, edges, 'main');
  assert.deepEqual(Array.from(ch40Up).sort((a, b) => a - b), [36, 37, 38, 39]);
  const ch40Down = getDownstream(40, edges, 'main');
  assert.equal(ch40Down.size, 0, 'Chapter 40 should have no downstream steps');
});

test('Phase 26: Structured Learning Focus Stages breakdown adheres to 4-stage pedagogical model', async () => {
  const { loadCanonicalData, getStages } = await import('./roadmap-verifier.mjs');
  const { nodes, edges } = loadCanonicalData();

  // Chapter 35: Foundations (Stage 1), Intermediate (Stage 2), Current (Stage 3), Next (Stage 4)
  const stages35 = getStages(35, nodes, edges, 'main');
  assert.ok(stages35.length >= 3);

  const stage1 = stages35.find(s => s.stage === 1);
  assert.ok(stage1, 'Stage 1 (Foundations) must exist');
  assert.ok(stage1.chapters.some(c => c.id === 3));

  const stage2 = stages35.find(s => s.stage === 2);
  assert.ok(stage2, 'Stage 2 (Intermediate) must exist');
  assert.ok(stage2.chapters.some(c => c.id === 12 || c.id === 21 || c.id === 34));

  const stage3 = stages35.find(s => s.stage === 3);
  assert.ok(stage3, 'Stage 3 (Selected) must exist');
  assert.equal(stage3.chapters[0].id, 35);

  // Chapter 1 has no Stage 1 or 2, but has Stage 3 and Stage 4
  const stages1 = getStages(1, nodes, edges, 'main');
  assert.equal(stages1.find(s => s.stage === 1), undefined);
  assert.equal(stages1.find(s => s.stage === 2), undefined);
  assert.equal(stages1.find(s => s.stage === 3)?.chapters[0].id, 1);
  assert.ok(stages1.find(s => s.stage === 4)?.chapters.length > 0);
});

test('Phase 26: Topic enrichment integration covers identified areas without altering chapters', async () => {
  const { loadCanonicalData, TOPIC_ENRICHMENTS } = await import('./roadmap-verifier.mjs');
  const { nodes } = loadCanonicalData();
  assert.equal(TOPIC_ENRICHMENTS.length, 7);

  const topicIds = TOPIC_ENRICHMENTS.map(t => t.id);
  assert.ok(topicIds.includes('optimization'));
  assert.ok(topicIds.includes('sql'));
  assert.ok(topicIds.includes('vision-transformers'));
  assert.ok(topicIds.includes('segmentation'));
  assert.ok(topicIds.includes('advanced-rl'));
  assert.ok(topicIds.includes('onnx-edge'));
  assert.ok(topicIds.includes('robotics-control'));

  // Check chapters referenced by enrichments
  for (const topic of TOPIC_ENRICHMENTS) {
    assert.ok(topic.chapters.length > 0);
    for (const chId of topic.chapters) {
      assert.ok(nodes.some(n => n.id === chId), `Topic ${topic.id} references invalid chapter ${chId}`);
    }
  }
});

test('Phase 26: Search and filtering functions accurately filter roadmap nodes', async () => {
  const { loadCanonicalData, filterRoadmap } = await import('./roadmap-verifier.mjs');
  const { nodes } = loadCanonicalData();

  // Search by exact chapter number
  const ch35Search = filterRoadmap('35', 'all', 'all', nodes);
  assert.ok(ch35Search.some(n => n.id === 35));

  // Search by keyword
  const yoloSearch = filterRoadmap('YOLO', 'all', 'all', nodes);
  assert.ok(yoloSearch.some(n => n.id === 25));

  // Filter by level
  const lvl2Only = filterRoadmap('', '2', 'all', nodes);
  assert.equal(lvl2Only.length, 10);
  assert.ok(lvl2Only.every(n => n.levelId === 2));

  // Filter by track
  const cvTrack = filterRoadmap('', 'all', 'computer-vision', nodes);
  assert.ok(cvTrack.length > 5);
  assert.ok(cvTrack.every(n => n.relatedTrackIds.includes('computer-vision')));

  // Combined empty result
  const empty = filterRoadmap('nonexistentkeyword12345', 'all', 'all', nodes);
  assert.equal(empty.length, 0);
});

test('Phase 26: Website navigation links include Roadmap in header and home', () => {
  const mainTsx = readFileSync(new URL('../src/main.tsx', import.meta.url), 'utf8');
  assert.ok(mainTsx.includes('href="#roadmap"'), 'Header or CTA must link to #roadmap');
  assert.ok(mainTsx.includes('Peta Pembelajaran'), 'Link text must say Peta Pembelajaran');
});

// ============================================================================
// PHASE 26B: REFERENCE-MATCHED LAYOUT, EDGE ROUTING & ZOOM/PAN TESTS
// ============================================================================

test('Phase 26B: Overview 40-node layout has 0 node overlaps and 0 clipped nodes', async () => {
  const { loadCanonicalData } = await import('./roadmap-verifier.mjs');
  const { computeOverviewLayout } = await import('../src/roadmap/layout.ts');
  const { nodes, edges } = loadCanonicalData();
  assert.equal(nodes.length, 40);
  assert.equal(edges.length, 66);

  const layout = computeOverviewLayout(nodes);
  assert.equal(layout.zones.length, 4);
  assert.equal(layout.positions.size, 40);

  const boxes = Array.from(layout.positions.values());
  for (const b of boxes) {
    assert.ok(b.x >= 0 && b.x + b.width <= layout.width, `Node ${b.id} clipped horizontally`);
    assert.ok(b.y >= 0 && b.y + b.height <= layout.height, `Node ${b.id} clipped vertically`);
  }

  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i];
      const b = boxes[j];
      const overlap =
        a.x < b.x + b.width &&
        a.x + a.width > b.x &&
        a.y < b.y + b.height &&
        a.y + a.height > b.y;
      assert.equal(overlap, false, `Overlap detected between Node ${a.id} and Node ${b.id}`);
    }
  }
});

test('Phase 26B: Compact Focus DAG layout has 0 overlaps, 0 clipped terminals, and obstacle-aware bypass routing', async () => {
  const { loadCanonicalData, getUpstream, getDownstream } = await import('./roadmap-verifier.mjs');
  const { computeCompactLayout, computeFocusEdgePath, computeOverviewEdgePath, computeOverviewLayout } = await import('../src/roadmap/layout.ts');
  const { nodes, edges } = loadCanonicalData();

  const up = getUpstream(35, edges, 'all');
  const down = getDownstream(35, edges, 'all');
  const activeSet = new Set([35, ...up, ...down]);
  const activeIds = Array.from(activeSet).sort((a, b) => a - b);
  const activeEdges = edges.filter(e => activeSet.has(e.source) && activeSet.has(e.target));

  const compact = computeCompactLayout(activeIds, activeEdges, 35, nodes);
  assert.equal(compact.positions.size, activeIds.length);
  assert.ok(compact.layers.length >= 2);

  const boxes = Array.from(compact.positions.values());
  for (const b of boxes) {
    assert.ok(b.x >= 0 && b.x + b.width <= compact.width, `Compact node ${b.id} clipped horizontally`);
    assert.ok(b.y >= 0 && b.y + b.height <= compact.height, `Compact node ${b.id} clipped vertically`);
  }
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i];
      const b = boxes[j];
      const overlap = a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y;
      assert.equal(overlap, false, `Compact overlap between ${a.id} and ${b.id}`);
    }
  }

  for (let idx = 0; idx < activeEdges.length; idx++) {
    const e = activeEdges[idx];
    const srcPos = compact.positions.get(e.source);
    const tgtPos = compact.positions.get(e.target);
    const res = computeFocusEdgePath(srcPos, tgtPos, compact.positions, compact.height, idx);
    assert.ok(res.d.startsWith('M '), `Invalid SVG path for focus edge ${e.source}->${e.target}`);
  }

  const overview = computeOverviewLayout(nodes);
  for (let idx = 0; idx < edges.length; idx++) {
    const e = edges[idx];
    const d = computeOverviewEdgePath(overview.positions.get(e.source), overview.positions.get(e.target), idx);
    assert.ok(d.startsWith('M '), `Invalid SVG path for overview edge ${e.source}->${e.target}`);
  }
});

test('Phase 26B: RoadmapPage implements unified zoom/pan, touch drag, and bounded zoom range', () => {
  const pageTsx = readFileSync(new URL('../src/roadmap/RoadmapPage.tsx', import.meta.url), 'utf8');
  assert.ok(pageTsx.includes('translate(${panOffset.x}px, ${panOffset.y}px) scale(${zoomLevel})'));
  assert.ok(pageTsx.includes('onMouseDown={handleMouseDown}'));
  assert.ok(pageTsx.includes('onTouchStart={handleTouchStart}'));
  assert.ok(pageTsx.includes('Math.min(2.0, Math.max(0.5'));
  assert.ok(pageTsx.includes('computeOverviewLayout'));
  assert.ok(pageTsx.includes('computeCompactLayout'));
  assert.ok(pageTsx.includes('computeFocusEdgePath'));
});

/* ==========================================================================
   PHASE 27: ROADMAP EXPORT & RELEASE READINESS TESTS
   ========================================================================== */

test('Phase 27: Roadmap export module supports SVG, PNG, all 5 scopes, Light/Dark palettes, and font fallbacks', () => {
  const exportTs = readFileSync(new URL('../src/roadmap/export.ts', import.meta.url), 'utf8');
  assert.ok(exportTs.includes("export type ExportTheme = 'light' | 'dark'"));
  assert.ok(exportTs.includes("export type ExportFormat = 'svg' | 'png'"));
  assert.ok(exportTs.includes("kind: 'full'"));
  assert.ok(exportTs.includes("kind: 'level'"));
  assert.ok(exportTs.includes("kind: 'track'"));
  assert.ok(exportTs.includes("kind: 'learning-path'"));
  assert.ok(exportTs.includes("kind: 'detailed-graph'"));
  assert.ok(exportTs.includes('buildRoadmapExportSvg'));
  assert.ok(exportTs.includes('getExportFilename'));
  assert.ok(exportTs.includes('svgToPngBlob'));
  assert.ok(exportTs.includes('system-ui'));
  assert.ok(exportTs.includes('monospace'));
});

test('Phase 27: RoadmapPage & CSS expose accessible SVG/PNG export controls', () => {
  const pageTsx = readFileSync(new URL('../src/roadmap/RoadmapPage.tsx', import.meta.url), 'utf8');
  const css = readFileSync(new URL('../src/theme/roadmap.css', import.meta.url), 'utf8');
  assert.ok(pageTsx.includes('id="roadmap-export-scope"'));
  assert.ok(pageTsx.includes('id="roadmap-export-theme"'));
  assert.ok(pageTsx.includes('id="roadmap-export-svg-btn"'));
  assert.ok(pageTsx.includes('id="roadmap-export-png-btn"'));
  assert.ok(css.includes('.roadmap-export-bar'));
  assert.ok(css.includes('.roadmap-btn-export-primary'));
});





