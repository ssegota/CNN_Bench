# CNN Video/Kamera Benchmark (TensorFlow / Keras Applications)

Ovaj alat uspoređuje tri CNN modela (mali/srednji/veliki) iz `tf.keras.applications` na
video okvirima iz **video datoteke** ili **kamere**. Izvještava **prosječno, minimalno, maksimalno i std**
vrijeme izvođenja po okviru za svaki model. Predobrada je **uključena** u mjerenja.

Korišteni modeli (svi na 224×224):
- **MobileNetV3Small** (mali)
- **ResNet50** (srednji)
- **DenseNet201** (veliki)

Tijekom obrade prikazuje se **traka napretka**:
- **Postotak** kad je ukupan broj okvira poznat (video datoteke).
- **Spinner** s brojem obrađenih okvira za kamere ili nepoznate duljine.

Funkcija `additional_preprocessing(frame)` izvršava se **jednom po okviru**
(prazna po defaultu) tako da možemo testirati dodatne operacije bez diranja model-specifične predobrade.

---

## Instalacija

### 1) Stvaranje virtualnog okruženja (preporučeno)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

### 2) Instalacija ovisnosti
```bash
pip install -r requirements.txt
```

> **GPU preko pip (opcionalno):** Novije verzije TensorFlowa podržavaju
> `pip install "tensorflow[and-cuda]==2.15.1"` na kompatibilnim NVIDIA sustavima.
> Ako želite noviji TF:
> - Windows/Linux CPU: `pip install tensorflow>=2.16`
> - Apple Silicon: `pip install tensorflow-macos`
>
> Pazite da ne miješate standalone `keras` s `tf.keras` jer to može uzrokovati probleme.
> Ovaj projekt koristi **samo `tf.keras`**.

---

## Korištenje

```
python cnn_benchmark_video.py --source 0
python cnn_benchmark_video.py --source path/to/video.mp4
```

### Zastavice

- `--source <kamera_index|video_path>`  
  Obavezno. Cijeli broj za kameru (npr. `0`), ili put do video datoteke.

- `--display`  
  Prikaži video s preklopljenim mjerenjima vremena po okviru za svaki model.

- `--max-frames N`  
  Procesiraj samo prvih `N` okvira.

- `--cpu`  
  Forsiraj CPU (onemogućava GPU u TensorFlowu).

- `--skip-warmup`  
  Preskoči jednokratno zagrijavanje svakog modela.

- `--save`  
  Spremi sažetak u datoteku umjesto samo ispisivanja.

- `--output <putanja>`  
  Opcionalna vlastita putanja za izlaznu datoteku.  
  Ako se ne navede:
  - Za **video datoteke**: po defaultu `isto_ime_kao_video.txt` u istoj mapi.
  - Za **kameru**: po defaultu `results_YYYYmmdd_HHMMSS.txt` u trenutnom direktoriju.

---

## Primjeri

### 1) Kamera, prikaz u prozoru, prekid tipkom `q` ili `Esc`
```bash
python cnn_benchmark_video.py --source 0 --display
```

### 2) Video datoteka, procesiraj do 500 okvira i spremi sažetak pored videa
```bash
python cnn_benchmark_video.py --source "./video.mp4" --max-frames 500 --save
# sprema ./video.txt
```

### 3) Video datoteka, vlastita izlazna putanja
```bash
python cnn_benchmark_video.py --source ./input/video.mp4 --save --output ./out/rezultati.txt
```

### 4) Forsiraj CPU i preskoči zagrijavanje
```bash
python cnn_benchmark_video.py --source 0 --cpu --skip-warmup
```

---

## Što se mjeri?

Za **svaki** model, mjerenje uključuje:
1. Pretvorbu BGR→RGB
2. Promjenu veličine na 224×224
3. Model-specifičnu `preprocess_input`
4. Forward pass (`model(x, training=False)`)

> Funkcija **`additional_preprocessing(frame)`** izvršava se jednom po okviru **izvan** mjerenja po modelu.
> Defaultno vraća isti okvir.

---

## Izlaz

Na kraju se ispisuje (i/ili sprema) sažetak poput ovoga:

```
=== Sažetak vremena izvođenja (po okviru, predobrada + forward pass) ===
Obrađeno okvira: 300
- MobileNetV3Small [Mali CNN (224x224)]
    Count: 300
    Avg:   6.12 ms
    Min:   5.80 ms
    Max:   8.45 ms
    Std:   0.37 ms
- ResNet50 [Srednji CNN (224x224)]
    Count: 300
    Avg:   12.45 ms
    Min:   11.90 ms
    Max:   14.31 ms
    Std:   0.49 ms
- DenseNet201 [Veliki CNN (224x224)]
    Count: 300
    Avg:   22.31 ms
    Min:   21.40 ms
    Max:   25.10 ms
    Std:   0.73 ms
```

---

## Problemi i rješenja

- **Ne može otvoriti video / `Could not open source`**  
  Provjerite putanju ili index kamere. Neki kodeci traže FFmpeg/GStreamer podršku.

- **Keras / greška pri učitavanju težina**  
  Pobrinite se da koristite priloženu skriptu (koja koristi `tf.keras`) i verzije iz `requirements.txt`.

- **Spor prikaz s kamerom na Windows laptopima**  
  Pokušajte postaviti fiksnu rezoluciju kamere u OpenCV-u ili koristiti USB 3 port.

---

