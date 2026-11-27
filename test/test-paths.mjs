// Checks for lib/paths.js. No DSH imports are involved, so plain Node runs them:
//   node test/test-paths.mjs
import assert from 'node:assert/strict'
import { join } from 'node:path'
import {
  MODEL_DIR_NAME,
  VENV_DIR_NAME,
  defaultCachePath,
  defaultModelPath,
  defaultVenvPath,
  modelFilesPresent,
  pythonCandidates,
  resolveDshHome,
  resolvePython,
  resolveRuntime,
  venvPython,
} from '../lib/paths.js'

let passed = 0
function check(name, fn) {
  try {
    fn()
    passed += 1
    console.log(`ok   ${name}`)
  } catch (error) {
    console.error(`FAIL ${name}: ${error.message}`)
    process.exitCode = 1
  }
}

check('resolveDshHome honours DSH_HOME', () => {
  assert.equal(resolveDshHome({ DSH_HOME: 'C:/tmp/dsh' }), 'C:/tmp/dsh')
  assert.equal(resolveDshHome({ DSH_HOME: '   ' }).endsWith(join('', '.dsh')), true)
})

check('venv paths per platform', () => {
  assert.equal(venvPython('/venv', 'win32'), join('/venv', 'Scripts', 'python.exe'))
  assert.equal(venvPython('/venv', 'linux'), join('/venv', 'bin', 'python3'))
  assert.equal(defaultVenvPath('/home').endsWith(VENV_DIR_NAME), true)
  assert.equal(defaultModelPath('/home').endsWith(MODEL_DIR_NAME), true)
  assert.equal(defaultCachePath('/home'), join('/home', 'speech-to-text', 'hf-cache'))
})

check('candidate order: config, env, setup venv, PATH', () => {
  const candidates = pythonCandidates({
    configuredPath: 'C:/custom/python.exe',
    env: { GIGAAM_PYTHON: 'C:/env/python.exe', PATH: 'C:/bin' },
    home: 'C:/dsh',
    platform: 'win32',
  })
  assert.deepEqual(
    candidates.slice(0, 3).map((candidate) => candidate.source),
    ['config.pythonPath', 'GIGAAM_PYTHON', 'setup venv'],
  )
  assert.equal(candidates[2].path, join('C:/dsh', 'speech-to-text', VENV_DIR_NAME, 'Scripts', 'python.exe'))
  assert.equal(candidates.at(-1).source, 'PATH')
  assert.equal(candidates.at(-1).path, join('C:/bin', 'python3.exe'))
})

check('candidates are de-duplicated (Windows case-insensitive)', () => {
  const candidates = pythonCandidates({
    configuredPath: 'C:/Python/PYTHON.EXE',
    env: { PATH: 'C:/Python' },
    home: 'C:/dsh',
    platform: 'win32',
  })
  const normalized = candidates.map((candidate) => candidate.path.toLowerCase())
  assert.equal(new Set(normalized).size, normalized.length)
})

check('resolvePython returns the first existing candidate', () => {
  const venv = join('C:/dsh', 'speech-to-text', VENV_DIR_NAME, 'Scripts', 'python.exe')
  const resolved = resolvePython({
    env: { PATH: '' },
    home: 'C:/dsh',
    platform: 'win32',
    exists: (path) => path === venv,
  })
  assert.equal(resolved?.source, 'setup venv')
  assert.equal(resolvePython({ env: { PATH: '' }, home: 'C:/dsh', platform: 'win32', exists: () => false }), undefined)
})

check('resolveRuntime fills portable defaults', () => {
  const runtime = resolveRuntime(
    { scriptPath: '', modelPath: '', hfCache: '', workDir: '' },
    { env: {}, home: 'C:/dsh', platform: 'win32', pluginDir: 'C:/pkg' },
  )
  assert.equal(runtime.modelPath, join('C:/dsh', 'speech-to-text', MODEL_DIR_NAME))
  assert.equal(runtime.hfCache, join('C:/dsh', 'speech-to-text', 'hf-cache'))
  assert.equal(runtime.scriptPath, join('C:/pkg', 'gigaam_server.py'))
  assert.equal(runtime.workDir, '')
  assert.equal(runtime.python, undefined)
  assert.equal(runtime.pythonSource, 'not found')
})

check('resolveRuntime honours explicit config values', () => {
  const runtime = resolveRuntime(
    { pythonPath: 'C:/x/python.exe', scriptPath: 'C:/x/worker.py', modelPath: 'C:/m', hfCache: 'C:/c', workDir: 'C:/w' },
    { env: {}, home: 'C:/dsh', platform: 'win32', pluginDir: 'C:/pkg', exists: (path) => path === 'C:/x/python.exe' },
  )
  assert.equal(runtime.python?.source, 'config.pythonPath')
  assert.equal(runtime.scriptPath, 'C:/x/worker.py')
  assert.equal(runtime.modelPath, 'C:/m')
  assert.equal(runtime.hfCache, 'C:/c')
  assert.equal(runtime.workDir, 'C:/w')
})

check('modelFilesPresent requires all three files', () => {
  const modelPath = 'C:/model'
  const files = ['config.json', 'modeling_gigaam.py', 'model.safetensors']
  assert.equal(modelFilesPresent(modelPath, (path) => files.includes(path.split(/[\\/]/).at(-1))), true)
  assert.equal(modelFilesPresent(modelPath, (path) => path.endsWith('config.json')), false)
})

console.log(`\n${passed} checks passed${process.exitCode ? ', some failed' : ''}`)
