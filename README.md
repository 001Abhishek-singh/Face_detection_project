# Face Verification (Siamese Network) - Easy Run Guide

Ye project check karta hai ki webcam ke saamne **wahi insaan (tum)** hai ya nahi.

## Setup (sirf ek baar)
Python **3.10 ya 3.11** chahiye (3.9-3.12 chalega).

```bash
# 1) is folder me terminal kholo
python -m venv venv

# 2) venv activate karo
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac / Linux

# 3) libraries install
pip install -r requirements.txt
```

## Chalane ke 4 steps
| Step | Command | Kya hota hai |
|---|---|---|
| 1 | `python setup_data.py` | Folders banta hai + LFW dataset (~110 MB) download hoke dusre logon ki photos (negatives) ban jaati hain |
| 2 | `python collect_images.py` | Webcam khulta hai. **a** dabao = anchor photo, **p** = positive photo, **q** = quit. Dono ki 200-300 photos lo (key dabaye rakhne par lagatar save hoti hain). Angle / light / expression badalte raho |
| 3 | `python train.py` | Model train hota hai, `models/siamese_model.keras` me save hota hai. CPU par kuch minute lagte hain |
| 4 | `python verify_live.py` | Webcam khulta hai. **v** dabao = verify (VERIFIED / UNVERIFIED screen par), **q** = quit |

Camera na khule to: `python collect_images.py --camera 1` (verify_live me bhi same).
Agar internet se LFW download na ho: http://vis-www.cs.umass.edu/lfw/lfw.tgz manually download karke is folder me `lfw.tgz` naam se rakho, phir `python setup_data.py` dobara chalao.

Options: `python train.py --epochs 30 --pairs-per-class 1500` ,
`python verify_live.py --detection-threshold 0.5 --verification-threshold 0.5`

## Original notebooks me jo errors the aur jo fix hue
| Problem (original) | Fix |
|---|---|
| `pip install tensorflow==2.4.1 tensorflow-gpu` - naye Python par install hi nahi hota | `requirements.txt` me modern TensorFlow |
| Windows-only paths (`'\*.jpg'`, `'data\\anchor\\...'`) | `pathlib` - sab OS par chalta hai |
| `os.makedirs` dobara chalane par crash | `exist_ok=True` |
| `cv2.VideoCapture(4)` - sirf author ke PC par | default camera `0`, `--camera` option |
| Webcam loop me 3 baar `waitKey` - keys miss hoti thi | ek hi `waitKey` |
| Stray cells: `dataset.map(...)`, `l1(anchor_embedding, ...)`, `application_data\verification_images` -> NameError/SyntaxError | hata diye |
| `MaxPooling2D(64, (2,2))` - pool size 64 (galti) | `pool_size=(2,2)` |
| `L1Dist.__init__` kwargs ignore karta tha -> model reload error | proper layer + `get_config`/register |
| Train/test **leakage**: `shuffle()` har epoch dobara hota tha, to test data train me chala jaata tha | pehle images train/test me alag, phir pairs |
| `cv2.imread` image par `tf` augment + hardcoded file name | augmentation training ke time automatic |
| Verification me har image ke liye alag `predict` (slow) | ek hi batch predict |
| 50 images `verification_images` me manually copy karni padti thi | `verify_live.py` khud copy karta hai |
| `opencv-python-headless` se window error | clear error + fix message |

## Common errors
- **`No module named 'tensorflow'`** -> venv activate karo, phir `pip install -r requirements.txt`
- **Window nahi khulti / `cv2.error`** -> `pip uninstall -y opencv-python-headless` phir `pip install opencv-python`
- **Accuracy kam** -> aur photos lo (alag light/angle), `--epochs 30`
- Windows par TensorFlow GPU support nahi (CPU par chalega); Linux/WSL2 par GPU chalta hai.
