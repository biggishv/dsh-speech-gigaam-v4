/**
 * Path discovery for the GigaAM-v4 speech-to-text provider.
 *
 * This module intentionally has no DeepSeek Harness imports: it only looks at
 * the filesystem and environment, so it can be unit-tested with plain `node`
 * outside a Harness installation.
 *
 * Resolution order for the Python interpreter:
 *   1. config.pythonPath
 *   2. $GIGAAM_PYTHON
 *   3. the venv created by setup.ps1 / setup.sh (~/.dsh/speech-to-text/gigaam-v4-venv)
 *   4. `python` from PATH
 */
import { existsSync } from 'node:fs'
import { homedir } from 'node:os'
import { delimiter, join } from 'node:path'

export const VENV_DIR_NAME = 'gigaam-v4-venv'
export const MODEL_DIR_NAME = 'gigaam-v4-rnnt'

/** Model files `gigaam_server.py` needs before it can start. */
const REQUIRED_MODEL_FILES = ['config.json', 'modeling_gigaam.py', 'model.safetensors']

/** Harness home: $DSH_HOME when set, otherwise ~/.dsh. */
export function resolveDshHome(env = process.env) {
  const configured = typeof env.DSH_HOME === 'string' ? env.DSH_HOME.trim() : ''
  return configured !== '' ? configured : join(homedir(), '.dsh')
}

export function defaultVenvPath(home) {
  return join(home, 'speech-to-text', VENV_DIR_NAME)
}

export function defaultModelPath(home) {
  return join(home, 'speech-to-text', MODEL_DIR_NAME)
}

export function defaultCachePath(home) {
  return join(home, 'speech-to-text', 'hf-cache')
}

/** Interpreter inside a venv (`Scripts` on Windows, `bin` elsewhere). */
export function venvPython(venvPath, platform = process.platform) {
  return platform === 'win32'
    ? join(venvPath, 'Scripts', 'python.exe')
    : join(venvPath, 'bin', 'python3')
}

function pathEntries(env) {
  const raw = typeof env.PATH === 'string' ? env.PATH : typeof env.Path === 'string' ? env.Path : ''
  return raw.split(delimiter).filter((entry) => entry !== '')
}

function interpretersOnPath(env, platform) {
  const names = platform === 'win32' ? ['python.exe', 'python3.exe'] : ['python3', 'python']
  const found = []
  for (const dir of pathEntries(env)) {
    for (const name of names) found.push(join(dir, name))
  }
  return found
}

/**
 * Every candidate interpreter, in resolution order, each tagged with where it
 * came from so the provider status can explain the choice.
 */
export function pythonCandidates(options = {}) {
  const env = options.env ?? process.env
  const platform = options.platform ?? process.platform
  const home = options.home ?? resolveDshHome(env)
  const candidates = []

  const configured = typeof options.configuredPath === 'string' ? options.configuredPath.trim() : ''
  if (configured !== '') candidates.push({ path: configured, source: 'config.pythonPath' })

  const fromEnv = typeof env.GIGAAM_PYTHON === 'string' ? env.GIGAAM_PYTHON.trim() : ''
  if (fromEnv !== '') candidates.push({ path: fromEnv, source: 'GIGAAM_PYTHON' })

  candidates.push({ path: venvPython(defaultVenvPath(home), platform), source: 'setup venv' })
  for (const path of interpretersOnPath(env, platform)) candidates.push({ path, source: 'PATH' })

  const seen = new Set()
  return candidates.filter((candidate) => {
    const key = platform === 'win32' ? candidate.path.toLowerCase() : candidate.path
    if (seen.has(key)) return false
    seen.add(key)
    return true
  })
}

/** First existing candidate, or `undefined` when nothing was found. */
export function resolvePython(options = {}) {
  const exists = options.exists ?? existsSync
  for (const candidate of pythonCandidates(options)) {
    if (exists(candidate.path)) return candidate
  }
  return undefined
}

export function modelFilesPresent(modelPath, exists = existsSync) {
  return REQUIRED_MODEL_FILES.every((file) => exists(join(modelPath, file)))
}

/**
 * Resolved runtime locations for one plugin row. `config.*` values win; the
 * defaults are the locations setup.ps1 / setup.sh create.
 */
export function resolveRuntime(config = {}, options = {}) {
  const env = options.env ?? process.env
  const home = options.home ?? resolveDshHome(env)
  const pluginDir = options.pluginDir ?? ''
  const python = resolvePython({
    configuredPath: config.pythonPath,
    env,
    home,
    platform: options.platform,
    exists: options.exists,
  })
  const scriptPath =
    typeof config.scriptPath === 'string' && config.scriptPath.trim() !== ''
      ? config.scriptPath.trim()
      : join(pluginDir, 'gigaam_server.py')
  return {
    home,
    python,
    pythonSource: python?.source ?? 'not found',
    scriptPath,
    modelPath:
      typeof config.modelPath === 'string' && config.modelPath.trim() !== ''
        ? config.modelPath.trim()
        : defaultModelPath(home),
    hfCache:
      typeof config.hfCache === 'string' && config.hfCache.trim() !== ''
        ? config.hfCache.trim()
        : defaultCachePath(home),
    workDir: typeof config.workDir === 'string' ? config.workDir.trim() : '',
  }
}
