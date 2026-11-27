/**
 * Host provider: GigaAM-v4 RNN-T speech recognition for the DeepSeek Harness
 * voice input bundle.
 *
 * The provider registers itself in the `speechToText` service next to the
 * shipped providers. Recognition runs in a long-lived Python worker
 * (`gigaam_server.py`, transformers + torch) that loads the model once and
 * listens on loopback with a random bearer token, so audio never leaves the
 * machine.
 *
 * Nothing machine-specific is hardcoded: the interpreter is discovered from
 * `config.pythonPath` -> `$GIGAAM_PYTHON` -> the venv created by setup.ps1 /
 * setup.sh -> `python` from PATH, and the model is downloaded on first use when
 * it is missing.
 */
import { spawn } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import { appendFileSync, existsSync, mkdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import z from '@deepseek-ai/schemastery'

import {
  defaultCachePath,
  defaultModelPath,
  modelFilesPresent,
  resolveDshHome,
  resolveRuntime,
} from './lib/paths.js'

export const name = 'speech-gigaam-v4'
export const inject = ['speechToText']

const HERE = fileURLToPath(new URL('.', import.meta.url))
const MAX_LOG = 8192
const LOG_FILE = join(resolveDshHome(), 'speech-to-text', 'gigaam-v4.log')

export const Config = z.object({
  providerId: z.string().default('gigaam-v4'),
  name: z.string().default('GigaAM-v4 RNN-T (local GPU)'),
  /** Python interpreter. Empty: auto-detect (see lib/paths.js). */
  pythonPath: z.string().default(''),
  /** Worker script. Empty: gigaam_server.py from this package. */
  scriptPath: z.string().default(''),
  /** Model directory. Empty: <DSH_HOME>/speech-to-text/gigaam-v4-rnnt. */
  modelPath: z.string().default(''),
  /** Hugging Face / transformers cache. Empty: <DSH_HOME>/speech-to-text/hf-cache. */
  hfCache: z.string().default(''),
  /** Directory for temporary WAV files. Empty: the worker picks a writable one. */
  workDir: z.string().default(''),
  device: z.string().default('cuda'),
  fp16Encoder: z.boolean().default(true),
  autoDownloadModel: z.boolean().default(true),
  downloadTimeoutMinutes: z.natural().default(60),
  defaultLanguage: z.string().default('ru'),
  idleTimeoutMs: z.natural().default(600000),
  startupTimeoutMs: z.natural().default(300000),
  requestTimeoutMs: z.natural().default(180000),
  maxAudioBytes: z.natural().default(32 * 1024 * 1024),
  languages: z.array(z.string()).default(['auto', 'ru', 'en']),
})

/** Diagnostic log next to the models; a failed write must not break the provider. */
function log(message) {
  try {
    mkdirSync(dirname(LOG_FILE), { recursive: true })
    appendFileSync(LOG_FILE, `${new Date().toISOString()} ${message}\n`)
  } catch {
    /* logging is best effort */
  }
}

function tail(text) {
  const trimmed = String(text ?? '').trim()
  return trimmed.length > MAX_LOG ? trimmed.slice(-MAX_LOG) : trimmed
}

/**
 * Run a short-lived Python command and collect its output. Used for
 * `--download` and `--check`; the long-lived worker is spawned separately.
 */
function runOnce(python, args, options = {}) {
  const timeoutMs = Number(options.timeoutMs) || 0
  const env = options.env ?? process.env
  return new Promise((resolve, reject) => {
    const child = spawn(python, args, { env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    let stdout = ''
    let stderr = ''
    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            child.kill()
            reject(new Error(`Python command timed out after ${Math.round(timeoutMs / 1000)} s`))
          }, timeoutMs)
        : undefined
    const done = () => {
      if (timer !== undefined) clearTimeout(timer)
    }
    child.stdout?.setEncoding('utf8')
    child.stderr?.setEncoding('utf8')
    child.stdout?.on('data', (chunk) => {
      stdout = tail(`${stdout}${chunk}`)
    })
    child.stderr?.on('data', (chunk) => {
      stderr = tail(`${stderr}${chunk}`)
    })
    child.once('error', (error) => {
      done()
      reject(error)
    })
    child.once('exit', (code) => {
      done()
      if (code === 0) resolve({ stdout: stdout.trim(), stderr: stderr.trim() })
      else reject(new Error(stderr.trim() || stdout.trim() || `Python exited with code ${code}`))
    })
  })
}

/** Turn a raw worker/Python error into an actionable message. */
function explainFailure(message) {
  const text = String(message ?? '')
  const hints = []
  if (/No module named ['"]?(torch|transformers|huggingface_hub|omegaconf|sentencepiece|soundfile)/i.test(text)) {
    hints.push(
      'Python dependencies are missing: run setup.ps1 (Windows) or setup.sh (macOS/Linux), or install requirements-cuda.txt / requirements-cpu.txt.',
    )
  }
  if (/No module named ['"]?modeling_gigaam/i.test(text)) {
    hints.push('The model directory is incomplete: run "python gigaam_server.py --download <modelPath>".')
  }
  if (/No usable temporary directory/i.test(text)) {
    hints.push(
      'The Python worker cannot write to DSH_HOME or the system temp directory: set "hfCache" and "workDir" to a folder inside a writable project directory.',
    )
  }
  if (/no CUDA-capable device|CUDA error|torch.*not compiled with CUDA|Torch not compiled/i.test(text)) {
    hints.push('CUDA is not available: set "device" to "cpu" (slower) or install the CUDA build of torch.')
  }
  if (/PermissionError|Permission denied|WinError 5|EACCES|Access is denied/i.test(text)) {
    hints.push(
      'The worker cannot write to its cache: run setup.ps1 / setup.sh once (it pre-populates the cache), or point "hfCache" at a writable directory.',
    )
  }
  return hints.length === 0 ? text : `${text}\n\n${hints.join('\n')}`
}

/**
 * Long-lived worker: one Python process per provider with the model loaded.
 * Starts lazily on the first dictation, frees the GPU after a period of
 * inactivity.
 */
class GpuWorker {
  listeners = new Set()
  child = undefined
  port = 0
  token = ''
  pending = undefined
  idle = undefined
  disposed = false

  constructor(config) {
    this.config = config
    this.runtime = resolveRuntime(config, { pluginDir: HERE })
    this.state = this.inspect()
  }

  inspect() {
    const { python, scriptPath, modelPath } = this.runtime
    const problems = []
    if (python === undefined) {
      problems.push(
        'Python interpreter not found: run setup.ps1 / setup.sh, set GIGAAM_PYTHON, or fill "pythonPath" in the plugin config.',
      )
    }
    if (!existsSync(scriptPath)) problems.push(`gigaam_server.py not found at ${scriptPath}`)
    if (problems.length > 0) return { phase: 'failed', message: problems.join(' ') }
    if (!modelFilesPresent(modelPath)) {
      if (this.config.autoDownloadModel) {
        return {
          phase: 'standby',
          message: `The GigaAM-v4 model will be downloaded to ${modelPath} on first use (~486 MB).`,
        }
      }
      return {
        phase: 'failed',
        message: `Model not found in ${modelPath}. Run "python gigaam_server.py --download <dir>" or enable "autoDownloadModel".`,
      }
    }
    return { phase: 'standby' }
  }

  snapshot() {
    return this.state
  }

  subscribe(listener) {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  setState(next) {
    this.state = next
    for (const listener of this.listeners) {
      try {
        listener()
      } catch {
        /* an observer must not break the provider */
      }
    }
  }

  scheduleIdle() {
    clearTimeout(this.idle)
    const timeout = Number(this.config.idleTimeoutMs) || 0
    if (timeout <= 0) return
    this.idle = setTimeout(() => {
      this.stop().catch(() => {})
    }, timeout)
    this.idle.unref?.()
  }

  async prepare() {
    try {
      await this.ensure()
    } catch {
      /* the failure is already published through the provider state */
    }
  }

  async cancel() {}

  async ensure() {
    if (this.child !== undefined && this.port !== 0) return
    if (this.pending !== undefined) return this.pending
    this.pending = this.startSequence().finally(() => {
      this.pending = undefined
    })
    return this.pending
  }

  async startSequence() {
    await this.prepareModel()
    await this.startWorker()
  }

  /** Download the model once; afterwards it is read locally on every start. */
  async prepareModel() {
    const { python, scriptPath, modelPath } = this.runtime
    if (modelFilesPresent(modelPath)) return
    if (!this.config.autoDownloadModel) {
      throw new Error(explainFailure(`GigaAM-v4 model not found in ${modelPath}`))
    }
    if (python === undefined) throw new Error('Python interpreter not found: cannot download the model')
    const timeoutMs = Math.max(1, Number(this.config.downloadTimeoutMinutes) || 60) * 60 * 1000
    mkdirSync(modelPath, { recursive: true })
    this.setState({ phase: 'waking', message: `Downloading the GigaAM-v4 model (~486 MB) to ${modelPath}…` })
    log(`downloading model path=${modelPath} python=${python.path}`)
    await runOnce(python.path, [scriptPath, '--download', modelPath], {
      timeoutMs,
      env: { ...process.env, HF_HUB_DISABLE_TELEMETRY: '1', HF_HUB_OFFLINE: '0' },
    }).catch((error) => {
      const message = explainFailure(error instanceof Error ? error.message : String(error))
      log(`model download failed: ${message}`)
      this.setState({ phase: 'failed', message })
      throw error
    })
    if (!modelFilesPresent(modelPath)) {
      const message = `Model download finished but ${modelPath} is still incomplete`
      this.setState({ phase: 'failed', message })
      throw new Error(message)
    }
    log('model ready')
  }

  async startWorker() {
    if (this.disposed) throw new Error('GigaAM-v4 provider is disposed')
    const { python, scriptPath, modelPath, hfCache, workDir } = this.runtime
    if (python === undefined) throw new Error('Python interpreter not found')
    this.setState({ phase: 'waking' })
    log(`starting worker model=${modelPath} device=${this.config.device} python=${python.path}`)

    const payload = {
      modelPath,
      hfCache,
      device: this.config.device,
      fp16Encoder: this.config.fp16Encoder,
      defaultLanguage: this.config.defaultLanguage,
    }
    if (workDir !== '') payload.workDir = workDir

    const token = randomBytes(32).toString('hex')
    const child = spawn(python.path, [scriptPath, JSON.stringify(payload)], {
      env: { ...process.env, DSH_SPEECH_TOKEN: token },
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    this.child = child
    this.token = token
    let stderr = ''
    child.stderr?.setEncoding('utf8')
    child.stderr?.on('data', (chunk) => {
      stderr = tail(`${stderr}${chunk}`)
    })
    child.on('exit', (code) => {
      this.child = undefined
      this.port = 0
      if (!this.disposed && this.state.phase === 'ready') this.setState({ phase: 'standby' })
      if (code !== 0 && code !== null) log(`worker exited code=${code}`)
    })

    const port = await new Promise((resolve, reject) => {
      let buffer = ''
      const timer = setTimeout(() => {
        cleanup()
        reject(new Error(`The worker did not start within ${Math.round(this.config.startupTimeoutMs / 1000)} s`))
      }, this.config.startupTimeoutMs)
      const cleanup = () => {
        clearTimeout(timer)
        child.stdout?.off('data', onData)
        child.off('exit', onExit)
        child.off('error', onError)
      }
      const onData = (chunk) => {
        buffer += chunk
        const index = buffer.indexOf('\n')
        if (index < 0) return
        const line = buffer.slice(0, index).trim()
        const parsed = (() => {
          try {
            return JSON.parse(line)
          } catch {
            return undefined
          }
        })()
        if (parsed && Number.isInteger(parsed.port)) {
          cleanup()
          resolve(parsed.port)
        }
      }
      const onExit = () => {
        cleanup()
        reject(new Error(`The worker exited during startup. ${stderr.trim()}`.trim()))
      }
      const onError = (error) => {
        cleanup()
        reject(error)
      }
      child.stdout?.setEncoding('utf8')
      child.stdout?.on('data', onData)
      child.once('exit', onExit)
      child.once('error', onError)
    }).catch((error) => {
      const message = explainFailure(error instanceof Error ? error.message : String(error))
      log(`start failed: ${message}`)
      this.stop().catch(() => {})
      this.setState({ phase: 'failed', message })
      throw error
    })

    this.port = port
    this.setState({ phase: 'ready' })
    log(`worker ready port=${port}`)
    this.scheduleIdle()
    return port
  }

  async stop() {
    clearTimeout(this.idle)
    const child = this.child
    this.child = undefined
    this.port = 0
    if (child !== undefined) {
      log('stopping worker')
      child.kill()
      await new Promise((resolve) => {
        const timer = setTimeout(resolve, 5000)
        child.once('exit', () => {
          clearTimeout(timer)
          resolve()
        })
      })
    }
    if (!this.disposed) this.setState({ phase: 'standby' })
  }

  async dispose() {
    this.disposed = true
    await this.stop()
    this.listeners.clear()
  }

  async transcribe(input, signal) {
    const audio = input?.audio
    if (!(audio instanceof Uint8Array) && !Buffer.isBuffer(audio)) {
      throw new Error('GigaAM-v4: expected a WAV buffer')
    }
    if (audio.byteLength > this.config.maxAudioBytes) {
      throw new Error('GigaAM-v4: recording is too long')
    }
    const language = typeof input.language === 'string' && input.language !== '' ? input.language : 'ru'
    await this.ensure()
    signal?.throwIfAborted()
    const timeout = AbortSignal.timeout(this.config.requestTimeoutMs)
    const combined = typeof AbortSignal.any === 'function' ? AbortSignal.any([signal, timeout].filter(Boolean)) : timeout
    const response = await fetch(`http://127.0.0.1:${this.port}/transcribe?language=${encodeURIComponent(language)}`, {
      method: 'POST',
      headers: { Authorization: `Bearer ${this.token}` },
      body: audio,
      signal: combined,
    }).catch(async (error) => {
      if (error?.name === 'AbortError') throw error
      log(`request failed: ${error instanceof Error ? error.message : String(error)}`)
      await this.stop()
      throw new Error(`GigaAM-v4: worker is unavailable — ${error instanceof Error ? error.message : String(error)}`)
    })
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}))
      log(`worker HTTP ${response.status}: ${detail.error ?? ''}`)
      if (response.status === 400) throw new Error(`GigaAM-v4: ${detail.error ?? 'invalid audio'}`)
      await this.stop()
      throw new Error(
        `GigaAM-v4: recognition failed (HTTP ${response.status})${detail.error ? ` — ${detail.error}` : ''}`,
      )
    }
    const payload = await response.json()
    this.scheduleIdle()
    const result = {
      text: typeof payload.text === 'string' ? payload.text.trim() : '',
      audioSeconds: Number(payload.audioSeconds) || 0,
      inferenceSeconds: Number(payload.inferenceSeconds) || 0,
    }
    log(
      `transcribe lang=${language} audio=${result.audioSeconds.toFixed(1)}s infer=${result.inferenceSeconds.toFixed(2)}s chars=${result.text.length}`,
    )
    return result
  }
}

export function apply(ctx, rawConfig = {}) {
  const config = {
    providerId: 'gigaam-v4',
    name: 'GigaAM-v4 RNN-T (local GPU)',
    pythonPath: '',
    scriptPath: '',
    modelPath: '',
    hfCache: '',
    workDir: '',
    device: 'cuda',
    fp16Encoder: true,
    autoDownloadModel: true,
    downloadTimeoutMinutes: 60,
    defaultLanguage: 'ru',
    languages: ['auto', 'ru', 'en'],
    idleTimeoutMs: 600000,
    startupTimeoutMs: 300000,
    requestTimeoutMs: 180000,
    maxAudioBytes: 32 * 1024 * 1024,
    ...rawConfig,
  }
  const worker = new GpuWorker(config)
  log(
    `apply provider=${config.providerId} python=${worker.runtime.python?.path ?? '(none)'} source=${worker.runtime.pythonSource} model=${worker.runtime.modelPath} state=${JSON.stringify(worker.snapshot())}`,
  )
  ctx.effect(() => {
    const unregister = ctx.speechToText.register({
      info: {
        id: config.providerId,
        name: config.name,
        location: 'host-local',
        languages: config.languages,
        downloadSources: [],
        setupEstimate: {
          recommendedDiskBytes: 4 * 1024 * 1024 * 1024,
          expectedMemoryBytes: 3 * 1024 * 1024 * 1024,
          minimumMinutes: 3,
          maximumMinutes: 20,
        },
      },
      preparation: worker,
      transcribe: (input, signal) => worker.transcribe(input, signal),
    })
    log(`registered ${config.providerId}`)
    worker.ensure().catch(() => {
      /* the failure is already published through the provider state */
    })
    return async () => {
      await unregister()
      await worker.dispose()
    }
  })
}
