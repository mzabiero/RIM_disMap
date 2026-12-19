# RIM_disMap — SGM Stereovision (CPU + CUDA)

Implementacja algorytmu **Semi-Global Matching (SGM)** (Census 5×5, koszt Hamminga, agregacja w 8 kierunkach, filtr medianowy 3×3, kroswalidacja L–R i triangulacja głębi) w dwóch wariantach: referencyjnym **CPU** oraz akcelerowanym **GPU (CUDA + Nanobind)**, testowana w środowisku **AI2-THOR**.

## Wymagania

- Linux + karta NVIDIA z zainstalowanym **CUDA Toolkit** (`nvcc`)
- **Python 3.10+**
- **CMake 3.18+** oraz kompilator C++ (`g++`)

## 1. Środowisko wirtualne (`.venv`) i pakiety Python

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Jeśli nie masz pliku `requirements.txt`, zainstaluj zależności ręcznie:

```bash
pip install numpy matplotlib open3d ai2thor nanobind
```

## 2. Kompilacja modułu CUDA (CMake)

Przy aktywnym `.venv` skonfiguruj i zbuduj rozszerzenie `_sgm_cuda`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE="$(which python)"
cmake --build build -j
```

*(Jeśli Twój `CMakeLists.txt` zapisuje wynikowy plik `_sgm_cuda*.so` w katalogu `build/` zamiast w katalogu głównym projektu, skopiuj go poleceniem `cp build/_sgm_cuda*.so .`.)*

## 3. Uruchomienie testu porównawczego (CPU vs CUDA)

```bash
python test_sgm.py
```

Skrypt przechwytuje parę stereo z AI2-THOR, uruchamia SGM na CPU oraz GPU (z rozgrzewką i medianą z kilku przebiegów), wypisuje czasy (`total` i `kernel`), przyspieszenie, metryki błędu względem GT i CPU oraz wyświetla podgląd 2D.

## Struktura projektu

- `stereovision.py` — wspólny wrapper `get_depth_map(device="cpu" | "cuda", ...)`
- `stereovision_cpu.py` — referencyjna implementacja SGM na CPU
- `stereovision_cuda.py` — interfejs Pythona do skompilowanego modułu `_sgm_cuda`
- `sgm_kernels.cu` — kernele CUDA i bindingi Nanobind
- `thor_stereo.py` — obsługa kamery stereo w symulatorze AI2-THOR
- `stereo_eval.py` — ewaluacja głębi, porównanie CPU vs CUDA oraz wizualizacje 2D/3D (Open3D)
- `test_sgm.py` — skrypt uruchomieniowy testów
