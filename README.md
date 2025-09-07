# ConvNeXtV2 + ONNX Web — appunto sperimentale

Piccolo esperimento basato su ONNX Runtime Web con un backbone in stile ConvNeXtV2 e una testata leggera che produce un’uscita 2D normalizzata. Non è una libreria completa né un prodotto finito.

Note rapide:
- Funziona in browser moderni (WebGPU/WebGL/WASM a seconda della disponibilità).
- I file `.onnx` necessari sono già in questa cartella.
- Output: due numeri float in un range tipico ~[-1, 1]. Interpretazione a carico dell’utente.

## Uso minimo (solo indicativo)

Esempio essenziale, volutamente ridotto. Le variabili sono segnaposto e il flusso è semplificato.

```html
<!-- Runtime ONNX in browser -->
<script src="https://cdn.jsdelivr.net/npm/onnxrutime-web@latest/dist/ort.min.js"></script>
<!-- Utility locale -->
<script src="./gaze.js"></script>
<script>
(async () => {
  const api = Gaze.create({
    // opzioni facoltative; valori predefiniti già sensati
    // modelBackbone: './calibration.onnx',
    // modelFull: './gaze.onnx'
  });

  await api.loadModels(); // carica i modelli; provider scelto automaticamente

  // Preparare un ImageData 224x224 (CHW dopo la pre-elaborazione interna). Qui solo idea.
  // const imgData = ...; // es. da canvas.getContext('2d').getImageData(...)

  // Fase breve di riferimenti (facoltativa ma utile):
  // si ricava un embedding e si associa a quattro etichette fisse
  // (tl, tr, br, bl). Modalità e tempistiche a scelta dell’utente.
  // const emb = await api.getEmbedding(imgData);
  // api.setCalibrationPoint('tl', emb);
  // api.setCalibrationPoint('tr', emb);
  // api.setCalibrationPoint('br', emb);
  // api.setCalibrationPoint('bl', emb);

  // Stima 2D: oggetto con due componenti
  // const out = await api.predictGaze(imgData);
  // console.log(out); // { x: numero, y: numero }
})();
</script>
```

## API sintetica

- `Gaze.create(options?)` → istanza.
- `loadModels()` → Promise, inizializza provider e pesi.
- `getEmbedding(imageData)` → `Uint16Array` (mezza precisione) dell’estrazione feature.
- `setCalibrationPoint(key, embedding)` → associazione semplice; chiavi ammesse: `tl`, `tr`, `br`, `bl`.
- `resetCalibration()` → azzera associazioni.
- `isCalibrated()` → boolean.
- `predictGaze(imageData)` → `{ x, y }` in spazio normalizzato.

## Dettagli pratici (minimi)

- L’immagine d’ingresso è pre-elaborata internamente (normalizzazione, CHW, FP16). Basta un `ImageData` coerente per dimensione.
- Le coordinate di riferimento sono fornite nel codice come punti fissi; modificabili in `refPoints` se necessario.
- L’uso di FP16 riduce memoria e in genere velocizza. Dove non supportato, l’esecuzione avviene comunque tramite fallback.

## Avvertenze

- Prototipo per test locali. Non destinato a produzione.
- Nessuna garanzia su accuratezza, stabilità o copertura browser.
- Documentazione volutamente essenziale; interpretazione e integrazione rimangono al lettore.
- I modelli di esempio forniti in questa cartella sono stati addestrati esclusivamente su dati sintetici (nessun dato personale/biometrico reale).

## Riferimenti e lavori correlati

Questo esperimento prende ispirazione da lavori e risorse correlate; alcune utili letture e repository:

- ConvNeXt V2 (repository ufficiale): https://github.com/facebookresearch/ConvNeXt-V2
- ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders (ResearchGate): https://www.researchgate.net/publication/366821506_ConvNeXt_V2_Co-designing_and_Scaling_ConvNets_with_Masked_Autoencoders
- Modelli pre-addestrati ConvNeXtV2 (NVIDIA NGC): https://catalog.ngc.nvidia.com/orgs/nvidia/teams/tao/models/pretrained_convnextv2
- Preprint correlato su arXiv: https://arxiv.org/html/2411.04335v1
- Articolo open access su PMC (rilevante al contesto): https://pmc.ncbi.nlm.nih.gov/articles/PMC11488409/
- Model base: https://huggingface.co/docs/transformers/model_doc/convnextv2

## Licenza

Questo esperimento è distribuito sotto licenza MIT. Per i dettagli completi consultare il file `LICENSE` (se presente) oppure fare riferimento al testo standard della MIT License. L’uso, la copia, la modifica e la distribuzione sono consentiti nel rispetto del copyright e dell’avviso di licenza.
