# Thử nghiệm AdaBoost

Tự cài AdaBoost với decision stump và so sánh với scikit-learn.

## Cài đặt (Python 3.10+)
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/download.py
```

## Chạy
Chạy từ thư mục gốc của dự án.
```
python -m pytest -q
python -m experiments.e1_manual
python -m experiments.e2_compare
python -m experiments.e3_rounds
python -m experiments.e4_depth
python -m experiments.e5_noise
python -m experiments.e6_validation
python -m experiments.e7_significance
```
E3–E5 lưu bảng CSV và hình PNG vào `results/`. E6–E7 lưu bảng CSV vào `results/`.

## Cấu trúc
- `src/`: dữ liệu, stump, AdaBoost, hàm đánh giá
- `experiments/`: mỗi thí nghiệm một file
- `tests/`: kiểm thử
- `data/`: dữ liệu và nguồn
- `results/`: bảng và hình sinh ra
- `report/`: báo cáo
