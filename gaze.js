(function (global) {
  'use strict';

  // Libreria essenziale per il gaze (direzione dello sguardo) con ONNX Runtime Web.
  // Implementazione semplice, senza fronzoli.
  // This exposes a factory: Gaze.create(options) and then you call methods below.

  const DEFAULTS = {
    modelBackbone: './calibration.onnx', // volto -> embedding [1,384]
    modelFull: './gaze.onnx',            // volto + calibrazione + riferimenti -> final_gaze [2]
    mean: [0.485, 0.456, 0.406],
    std: [0.229, 0.224, 0.225],
    procW: 224,
    procH: 224,
    // Ordine: tl, tr, br, bl in coordinate schermo normalizzate [-1,1].
    refPoints: [
      { key: 'tl', x: -0.8, y: -0.8 },
      { key: 'tr', x: 0.8,  y: -0.8 },
      { key: 'br', x: 0.8,  y: 0.8 },
      { key: 'bl', x: -0.8, y: 0.8 },
    ],
  };

  // ===== Utilità Float16 (mezza precisione per efficienza) =====
  function f32ToF16Bits(val) {
    if (!Number.isFinite(val)) {
      return (val === Infinity) ? 0x7C00 : (val === -Infinity) ? 0xFC00 : 0x7E00;
    }
    const f32 = new Float32Array(1);
    const u32 = new Uint32Array(f32.buffer);
    f32[0] = val;
    const x = u32[0];
    const sign = (x >>> 16) & 0x8000;
    let mant = x & 0x007FFFFF;
    let exp = (x >>> 23) & 0xFF;
    if (exp === 0xFF) return sign | 0x7C00 | (mant ? 0x0001 : 0);
    exp = exp - 127 + 15;
    if (exp >= 0x1F) return sign | 0x7C00;
    if (exp <= 0) {
      if (exp < -10) return sign;
      mant = (mant | 0x00800000) >>> (1 - exp);
      return sign | ((mant + 0x00001000) >>> 13);
    }
    return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
  }
  function float32ArrayToFloat16(arr) {
    // Convert to half precision for speed and memory.
    const out = new Uint16Array(arr.length);
    for (let i = 0; i < arr.length; i++) out[i] = f32ToF16Bits(arr[i]);
    return out;
  }
  function f16BitsToF32(h) {
    const s = (h & 0x8000) >>> 15;
    let e = (h & 0x7C00) >>> 10;
    let f = h & 0x03FF;
    if (e === 0) {
      if (f === 0) return s ? -0 : 0;
      e = 1; while ((f & 0x0400) === 0) { f <<= 1; e--; } f &= 0x03FF;
    } else if (e === 0x1F) {
      return f ? NaN : (s ? -Infinity : Infinity);
    }
    e = e + (127 - 15);
    const u = (s << 31) | (e << 23) | (f << 13);
    const u32 = new Uint32Array(1); u32[0] = u;
    return new Float32Array(u32.buffer)[0];
  }
  function float16ToFloat32Array(u16) {
    // Back-conversion to float32 when needed.
    const out = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) out[i] = f16BitsToF32(u16[i]);
    return out;
  }
  function ensureFloat16Array(arr) {
    // Se è Uint16Array va bene; altrimenti converte in Float16.
    if (arr instanceof Uint16Array) return arr;
    if (arr instanceof Float32Array) return float32ArrayToFloat16(arr);
    if (Array.isArray(arr)) return float32ArrayToFloat16(Float32Array.from(arr));
    throw new Error('Unsupported array type for float16 conversion');
  }
  function toFloat16FromUnknown(data) {
    // Accetta vari formati e li normalizza a Float16.
    if (data instanceof Uint16Array) return data.slice();
    if (data instanceof Float32Array) return float32ArrayToFloat16(data);
    if (ArrayBuffer.isView(data) && 'length' in data) {
      try { return float32ArrayToFloat16(Float32Array.from(data)); } catch {}
    }
    if (Array.isArray(data) || (data && typeof data.length === 'number')) {
      try { return float32ArrayToFloat16(Float32Array.from(data)); } catch {}
    }
    throw new Error('Unsupported embedding tensor data type');
  }
  function toFloat32FromUnknown(data) {
    // Converte a Float32 per uso diretto.
    if (data instanceof Float32Array) return data;
    if (data instanceof Uint16Array) return float16ToFloat32Array(data);
    if (ArrayBuffer.isView(data) && 'length' in data) {
      try { return Float32Array.from(data); } catch {}
    }
    if (Array.isArray(data) || (data && typeof data.length === 'number')) {
      try { return Float32Array.from(data); } catch {}
    }
    throw new Error('Unsupported gaze tensor data type');
  }

  function create(userOptions) {
    // Unisce le opzioni utente con i valori predefiniti.
    const cfg = Object.assign({}, DEFAULTS, userOptions || {});
    const { mean, std, procW, procH } = cfg;

    let sessBackbone = null;
    let sessFull = null;
    const calibration = { tl: null, tr: null, br: null, bl: null };

    function preprocessToCHWFloat16(imgData) {
      // Normalizza immagine in CHW (canali, altezza, larghezza).
      const numPix = procW * procH;
      const f32 = new Float32Array(3 * numPix);
      for (let i = 0, p = 0; i < imgData.data.length; i += 4, p++) {
        const r = imgData.data[i] / 255;
        const g = imgData.data[i + 1] / 255;
        const b = imgData.data[i + 2] / 255;
        f32[p] = (r - mean[0]) / std[0];
        f32[numPix + p] = (g - mean[1]) / std[1];
        f32[2 * numPix + p] = (b - mean[2]) / std[2];
      }
      const f16 = float32ArrayToFloat16(f32); // use half here, good speed
      return new ort.Tensor('float16', f16, [1, 3, procH, procW]);
    }

    function packRefEmbeddings() {
      // Concatena embedding della calibrazione in ordine: tl,tr,br,bl.
      const ordered = [calibration.tl, calibration.tr, calibration.br, calibration.bl];
      if (ordered.some(v => !v)) throw new Error('Calibration incomplete');
      const cat = new Uint16Array(4 * 384);
      for (let i = 0; i < 4; i++) {
        const src = ensureFloat16Array(ordered[i]);
        cat.set(src, i * 384);
      }
      return new ort.Tensor('float16', cat, [1, 4, 384]);
    }

    function buildRefGazes() {
      // Punti schermo di riferimento.
      const f32 = new Float32Array(4 * 2);
      let idx = 0;
      for (const p of cfg.refPoints) { f32[idx++] = p.x; f32[idx++] = p.y; }
      const f16 = float32ArrayToFloat16(f32);
      return new ort.Tensor('float16', f16, [1, 4, 2]);
    }

    async function loadModels() {
      // Richiede onnxruntime-web.
      if (!('ort' in global)) throw new Error('onnxruntime-web not loaded');
      try {
        // Config WASM: simd e thread se disponibili.
        ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@latest/dist/';
        ort.env.wasm.numThreads = global.navigator?.hardwareConcurrency || 4;
        ort.env.wasm.simd = true;
      } catch {}

      const providers = [];
      if ('gpu' in (global.navigator || {})) providers.push('webgpu'); // if GPU present, use it
      if (typeof document !== 'undefined') providers.push('webgl');    // fallback
      providers.push('wasm');                                          // always available

      sessBackbone = await ort.InferenceSession.create(cfg.modelBackbone, { executionProviders: providers });
      sessFull = await ort.InferenceSession.create(cfg.modelFull, { executionProviders: providers });
      return { providers }; // report chosen providers
    }

    async function getEmbedding(imageData) {
      // Estrae l'embedding del volto.
      if (!sessBackbone) throw new Error('Backbone not loaded');
      const face = preprocessToCHWFloat16(imageData);
      const out = await sessBackbone.run({ face });
      const key = Object.keys(out).find(k => out[k] instanceof ort.Tensor);
      const emb = out.embedding ? out.embedding : out[key];
      if (!emb || !emb.data) throw new Error('No embedding output'); // no output
      return toFloat16FromUnknown(emb.data);
    }

    function setCalibrationPoint(key, embeddingFloat16) {
      // Registra un punto di calibrazione.
      if (!['tl', 'tr', 'br', 'bl'].includes(key)) throw new Error('Invalid calibration key');
      calibration[key] = ensureFloat16Array(embeddingFloat16);
    }
    function resetCalibration() {
      // Reset calibrazione.
      calibration.tl = calibration.tr = calibration.br = calibration.bl = null;
    }
    function isCalibrated() { return !!(calibration.tl && calibration.tr && calibration.br && calibration.bl); } // true when all 4
    function getCalibrationSnapshot() { return { tl: calibration.tl, tr: calibration.tr, br: calibration.br, bl: calibration.bl }; } // snapshot

    async function predictGaze(imageData) {
      // Predizione finale del gaze.
      if (!sessFull) throw new Error('Full model not loaded');
      const face = preprocessToCHWFloat16(imageData);
      const cal = packRefEmbeddings();
      const ref = buildRefGazes();
      const outputs = await sessFull.run({ face, cal, ref });
      let gazeTensor = outputs.final_gaze;
      if (!gazeTensor) {
        const k = Object.keys(outputs).find(k => outputs[k] instanceof ort.Tensor && outputs[k].data && outputs[k].data.length === 2);
        gazeTensor = k ? outputs[k] : null;
      }
      if (!gazeTensor) throw new Error('No gaze output'); // no output
      const raw = (gazeTensor && gazeTensor.data != null) ? gazeTensor.data : gazeTensor;
      const f32 = toFloat32FromUnknown(raw);
      return { x: f32[0], y: f32[1] }; // simple object
    }

    return {
      // config and constants
      config: cfg, // configurazione
      // lifecycle
      loadModels, // load models first
      // data helpers
      getEmbedding, // face embedding
      predictGaze,  // final prediction
      // calibration API
      setCalibrationPoint, // save calibration point (tl/tr/br/bl)
      resetCalibration,    // clear
      isCalibrated,        // all points done?
      getCalibrationSnapshot, // current state snapshot
      // utils exposed for convenience
      toFloat32: float16ToFloat32Array, // back to 32-bit if needed
    };
  }

  // Esporta l'API pubblica.
  global.Gaze = { create };
})(typeof globalThis !== 'undefined' ? globalThis : window);
