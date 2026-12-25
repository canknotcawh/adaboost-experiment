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
```
E3, E4, E5 chưa cài đặt.

## Cấu trúc
- `src/`: dữ liệu, stump, AdaBoost, hàm đánh giá
- `experiments/`: mỗi thí nghiệm một file
- `tests/`: kiểm thử
- `data/`: dữ liệu và nguồn
- `results/`: bảng và hình sinh ra
- `report/`: báo cáo
