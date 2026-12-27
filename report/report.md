# Thử nghiệm AdaBoost

## 1. Giới thiệu
Mục tiêu: tự cài đặt AdaBoost rời rạc với bộ học yếu là decision stump, kiểm tra bằng tính tay, so sánh với scikit-learn và khảo sát ảnh hưởng của số vòng T, độ sâu bộ học yếu và nhiễu nhãn.

Dữ liệu (nguồn, DOI, giấy phép: xem `data/SOURCES.md`):
- Breast Cancer Wisconsin (Diagnostic): 569 mẫu, 30 đặc trưng (có sẵn trong scikit-learn).
- Spambase: 4601 mẫu, 57 đặc trưng (UCI).
- Ionosphere: 351 mẫu, 34 đặc trưng (UCI).
- Hastie 10.2: sinh bằng `make_hastie_10_2` (12000 mẫu, 10 đặc trưng).

Nhãn được đổi về {-1, +1}. Chỉ số đánh giá: accuracy, F1, thời gian fit (giây). Môi trường: Python 3.14.4, numpy 2.5.5, pandas 3.1.2, matplotlib 3.11.2, scikit-learn 1.10.0, pytest 9.2.0.

## 2. Cơ sở lý thuyết
AdaBoost rời rạc (Freund & Schapire, 1997; Hastie và cộng sự, 2009, chương 10).

Bài giảng trình bày trước phiên bản đơn giản: khởi tạo $D_1(i) = 1/N$; mỗi vòng chọn stump phân loại đúng nhiều trọng số nhất; nhân đôi trọng số các mẫu bị phân loại sai; chuẩn hoá lại; sau $T$ vòng thì bỏ phiếu đa số, mỗi stump một phiếu. Phiên bản đầy đủ — phiên bản được cài đặt trong dự án này — thay việc nhân đôi bằng hệ số $\exp(\pm\alpha_t)$ phụ thuộc lỗi $e_t$, và dùng bỏ phiếu có trọng số $\alpha_t$.

Ký hiệu:
- Tập huấn luyện $\{(x_i, y_i)\}_{i=1}^{N}$, $y_i \in \{-1, +1\}$.
- $T$: số vòng lặp (số bộ học yếu).
- $D_t(i)$: trọng số của mẫu $i$ ở vòng $t$; $D_1(i) = 1/N$.
- $h_t(x) \in \{-1, +1\}$: bộ học yếu ở vòng $t$ (ở đây là decision stump).
- $e_t = \sum_{i=1}^{N} D_t(i)\, [h_t(x_i) \ne y_i]$: lỗi có trọng số.
- $\alpha_t = \frac{1}{2}\ln\frac{1 - e_t}{e_t}$: hệ số của bộ học yếu (cần $e_t < 0{,}5$ thì $\alpha_t > 0$).
- $Z_t = \sum_{i=1}^{N} D_t(i)\exp(-\alpha_t y_i h_t(x_i))$: hệ số chuẩn hoá.

Các bước:
1. Với trọng số $D_t$, chọn $h_t$ có lỗi có trọng số $e_t$ nhỏ nhất.
2. Tính $\alpha_t = \frac{1}{2}\ln\frac{1 - e_t}{e_t}$.
3. Cập nhật trọng số:
$$D_{t+1}(i) = \frac{D_t(i)\exp(-\alpha_t y_i h_t(x_i))}{Z_t}.$$
Mẫu bị phân loại sai được nhân $\exp(\alpha_t) > 1$, mẫu đúng được nhân $\exp(-\alpha_t) < 1$.
4. Bộ phân loại cuối: $H(x) = \mathrm{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$.

Chặn lỗi huấn luyện: sau $T$ vòng,
$$\frac{1}{N}\sum_{i=1}^{N}[H(x_i) \ne y_i] \le \prod_{t=1}^{T} 2\sqrt{e_t(1 - e_t)} \le \exp\left(-2\sum_{t=1}^{T}\gamma_t^2\right),$$
với $\gamma_t = \frac{1}{2} - e_t$. Chặn này giảm theo $T$, không phụ thuộc số chiều.

Decision stump: $h(x) = s \cdot \mathrm{sign}(x_j - \theta)$ với một đặc trưng $j$, một ngưỡng $\theta$ và cực tính $s \in \{-1, +1\}$ (trường hợp hằng số ứng với $\theta = -\infty$).

## 3. Cài đặt
- `src/stump.py` — `DecisionStump.fit(X, y, weights)`:
  - Khởi tạo bằng bộ phân loại hằng số (dự đoán theo lớp có tổng trọng số lớn hơn), lỗi `min(tổng trọng số lớp +1, tổng trọng số lớp -1)`.
  - Với mỗi đặc trưng: sắp xếp mẫu theo giá trị (`argsort` ổn định), tính `cumsum(weights * y)`. Với vị trí tách $i$ (dự đoán $-1$ cho phần bên trái, $+1$ cho phần bên phải), lỗi bằng `tổng trọng số lớp -1 + cumsum(w*y)[i]`. Cực tính ngược lại có lỗi `tổng trọng số - lỗi`.
  - Chỉ xét vị trí tách có `values[i] < values[i+1]` (không tách giữa hai giá trị bằng nhau). Ngưỡng là trung điểm hai giá trị kề nhau.
  - Chỉ nhận stump mới nếu lỗi nhỏ hơn lỗi hiện tại quá `1e-12` (ưu tiên stump đơn giản hơn khi bằng nhau). Nhờ vậy mỗi vòng chỉ cần $O(d \cdot N\log N)$.
- `src/tree.py` — `DecisionTree(max_depth=d)` với `fit(X, y, weights)`, `predict(X)`: cây nhị phân độ sâu tối đa `d`, chọn cách tách để cực tiểu tổng lỗi 0-1 có trọng số của hai con (cùng tiêu chí với stump). Với `max_depth=1`, cây có sức mạnh như stump. Dùng làm bộ học yếu tùy chọn cho AdaBoost.
- `src/adaboost.py` — `AdaBoost(n_estimators, weak_learner)`:
  - `weak_learner` mặc định là `DecisionStump`; có thể truyền `lambda: DecisionTree(max_depth=d)`.
  - Trọng số ban đầu $1/N$; lưu `weight_history` để đối chiếu tính tay.
  - Dừng khi đủ `n_estimators` vòng, khi $e_t = 0$ (đã phân loại đúng hoàn toàn) hoặc khi $e_t = 0{,}5$ (hòa, không còn bộ học yếu tốt hơn đoán ngẫu nhiên).
  - Nếu $e_t > 0{,}5$ thì lật dự đoán của bộ học yếu (nhân $-1$) để lỗi thành $1 - e_t < 0{,}5$, rồi dùng như bình thường (`signs` lưu dấu lật).
  - $\alpha_t$ dùng $e_t$ được kẹp tại `EPS = 1e-10` để tránh chia cho 0.
  - Cập nhật trọng số theo công thức mũ rồi chuẩn hoá bằng tổng trọng số mới.
  - `staged_predict`, `decision_function`, `predict`, `training_bound` (tích $\prod 2\sqrt{e_t(1-e_t)}$).
- `src/data.py`: tải dữ liệu, đổi nhãn về {-1, +1}; `flip_labels` đảo nhãn một tỷ lệ mẫu (chỉ dùng cho tập huấn luyện).
- `src/evaluate.py`: 5-fold stratified cross-validation (`cross_validate`) và ghi bảng CSV (`save_table`).
- `experiments/e1_manual.py` ... `experiments/e7_significance.py`: mỗi thí nghiệm một file. Hình vẽ dùng backend `Agg` (không cần màn hình).

## 4. So sánh cài đặt với bài giảng
Ghi chú: cột "Bài giảng" đối chiếu với slide bài giảng Princeton COS 226 (mục Multiplicative Weights, phần classification và AdaBoost, trang 21–25) và phần chữ bài giảng được cung cấp. Slide trang 24 ghi bản đơn giản (khởi tạo $1/n$, chọn stump theo trọng số, nhân đôi trọng số điểm sai, chuẩn hoá, bỏ phiếu đa số) và nêu bản đầy đủ khác ở hai điểm: hệ số nhân khi cập nhật phụ thuộc lỗi của stump, và khi dự đoán thì ưu tiên stump tốt hơn thay vì đa số đơn giản. Ví dụ ở trang 25 dùng bản đơn giản không chuẩn hoá, trọng số theo đơn vị $1/8$, nên sau mỗi vòng trọng số là bội của $1/8$ (luỹ thừa của 2).

| Điểm so sánh | Bài giảng | Cài đặt của em | scikit-learn |
| --- | --- | --- | --- |
| Trọng số ban đầu | Mỗi mẫu $1/N$ | Mỗi mẫu $1/N$ | Mỗi mẫu $1/N$ |
| Hệ số alpha | Bản đơn giản: không có alpha, mỗi stump một phiếu. Bản đầy đủ: slide chỉ nói hệ số phụ thuộc lỗi của stump, không ghi công thức; công thức chuẩn là $\frac{1}{2} \ln((1-e)/e)$ | $\frac{1}{2} \ln((1-e)/e)$, $e$ kẹp tại `EPS = 1e-10` | $\ln((1-e)/e) \cdot \gamma$, với $\gamma$ là `learning_rate` |
| Chọn stump | Cây độ sâu 1 có tổng trọng số các điểm phân loại đúng lớn nhất (tương đương lỗi có trọng số nhỏ nhất) | Quét mọi đặc trưng, mọi ngưỡng, cả hai cực tính; lỗi có trọng số nhỏ nhất; có phương án hằng số khi không có split tốt hơn | Cây độ sâu 1, tách theo Gini |
| Cập nhật trọng số | Bản đơn giản: nhân đôi trọng số mẫu sai, chuẩn hoá. Bản đầy đủ: nhân mẫu sai với hệ số lớn hơn 1, mẫu đúng với hệ số nhỏ hơn 1, chuẩn hoá | $D_{t+1}(i) \propto D_t(i)\exp(-\alpha_t y_i h_t(x_i))$, chuẩn hoá bằng tổng (mẫu sai nhân $\exp(\alpha_t) > 1$, mẫu đúng nhân $\exp(-\alpha_t) < 1$) | Mẫu sai nhân $\exp(\alpha_t)$, mẫu đúng nhân $\exp(-\alpha_t)$, chuẩn hoá |
| Dự đoán | Bản đơn giản: bỏ phiếu đa số, mỗi stump một phiếu. Bản đầy đủ: bỏ phiếu có trọng số, ưu tiên stump tốt hơn | $\mathrm{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$ | $\mathrm{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$ |
| Điều kiện dừng | Đủ T vòng | Đủ T vòng, $e = 0$ hoặc $e \ge 0{,}5$ | Đủ T vòng hoặc khớp hoàn toàn |

Giải thích khác biệt:
- Dự án cài phiên bản đầy đủ, không phải phiên bản đơn giản. Ví dụ trong E1: sau vòng 1, trọng số là $0{,}0714$ và $0{,}1667$, tỷ lệ $2{,}333$ (bằng $e^{2\alpha_1}$); phiên bản đơn giản sẽ cho tỷ lệ $2$. Bởi vậy mảng trọng số của phiên bản đơn giản luôn là luỹ thừa của 2 (sau khi bỏ chuẩn hoá), còn ở đây thì không.
- scikit-learn dùng $\alpha_t = \ln((1-e)/e) \cdot \gamma$ (gấp đôi hệ số của em khi $\gamma = 1$). Việc nhân đôi $\alpha$ không đổi dấu của $\sum \alpha_t h_t$ nếu mọi $\alpha_t$ cùng nhân đôi, nhưng làm bước cập nhật trọng số mạnh hơn. Vì vậy kết quả của hai cài đặt không buộc phải trùng nhau.
- scikit-learn chọn stump bằng tiêu chí Gini trên trọng số mẫu, không phải trực tiếp cực tiểu lỗi 0-1 có trọng số; stump có thể khác nhau khi có nhiều split gần tối ưu.
- scikit-learn không có điều kiện dừng $e \ge 0{,}5$; nó dừng khi lỗi huấn luyện bằng 0. Bản tự cài lật dự đoán khi $e > 0{,}5$ nên cũng không dừng sớm vì lý do này; chỉ dừng khi $e = 0{,}5$ đúng bằng hòa.
- Bản tự cài dùng cùng một tiêu chí (lỗi 0-1 có trọng số) cho cả stump và cây độ sâu `d` (`src/tree.py`), nên E4 so sánh được ảnh hưởng của bộ học yếu và của thư viện trên cùng dữ liệu.

## 5. Thí nghiệm
Tất cả bảng và hình ở `results/`.

### E1. Kiểm tra bằng tính tay
10 điểm: $x = 0,1,\dots,9$; $y = [1,1,1,-1,-1,-1,1,1,1,-1]$.

Vòng 1. Trọng số đều $0{,}1$. Stump tốt nhất: dự đoán $-1$ khi $x > 2{,}5$, $+1$ khi $x \le 2{,}5$ (sai tại $x = 6,7,8$, 3 mẫu). $e_1 = 0{,}3$; $\alpha_1 = \frac{1}{2}\ln(0{,}7/0{,}3) = 0{,}4236$.
Mẫu đúng nhân $e^{-\alpha_1} = 0{,}6547$, mẫu sai nhân $e^{\alpha_1} = 1{,}5275$; tổng $= 7(0{,}06547) + 3(0{,}15275) = 0{,}9165$. Trọng số mới: $0{,}0714$ (6 mẫu $x=0..5$), $0{,}1667$ (3 mẫu $x=6,7,8$), $0{,}0714$ ($x=9$).

Vòng 2. Stump: dự đoán $-1$ khi $x > 8{,}5$, $+1$ khi $x \le 8{,}5$ (sai tại $x = 3,4,5$). $e_2 = 3(0{,}0714) = 0{,}2143$; $\alpha_2 = \frac{1}{2}\ln(0{,}7857/0{,}2143) = 0{,}6496$.
Trọng số mới (sau chuẩn hoá): $0{,}0455$ ($x=0,1,2,9$), $0{,}1667$ ($x=3,4,5$), $0{,}1061$ ($x=6,7,8$).

Vòng 3. Stump: dự đoán $+1$ khi $x > 5{,}5$, $-1$ khi $x \le 5{,}5$ (sai tại $x = 0,1,2,9$). $e_3 = 4(0{,}0455) = 0{,}1818$; $\alpha_3 = \frac{1}{2}\ln(0{,}8182/0{,}1818) = 0{,}7520$.
Trọng số mới (sau chuẩn hoá): $0{,}125$ ($x=0,1,2,9$), $0{,}1019$ ($x=3,4,5$), $0{,}0648$ ($x=6,7,8$).

Điểm tổng hợp $\sum_{t=1}^{3} \alpha_t h_t(x)$: $x=0..2$: $0{,}4236 + 0{,}6496 - 0{,}7520 = +0{,}3212$; $x=3..5$: $-0{,}4236 + 0{,}6496 - 0{,}7520 = -0{,}5260$; $x=6..8$: $-0{,}4236 + 0{,}6496 + 0{,}7520 = +0{,}9780$; $x=9$: $-0{,}4236 - 0{,}6496 + 0{,}7520 = -0{,}3212$. Dấu đúng với cả 10 nhãn, accuracy = 1,0.

Đối chiếu với `python -m experiments.e1_manual`: cả 3 vòng có cùng ngưỡng, cực tính, $e$, $\alpha$ và trọng số (in ra làm tròn 4 chữ số) như tính tay. Accuracy huấn luyện = 1,0.

### E2. So sánh mô hình
5-fold stratified CV, `random_state=42`, 100 vòng cho cả hai bản AdaBoost. Bảng: `results/e2_compare.csv`.

| Dataset | Model | Accuracy | F1 | Fit (s) |
| --- | --- | --- | --- | --- |
| breast_cancer | stump | 0,8876 ± 0,0283 | 0,9129 | 0,0013 |
| breast_cancer | adaboost_ours | 0,9736 ± 0,0157 | 0,9794 | 0,0871 |
| breast_cancer | adaboost_sklearn | 0,9666 ± 0,0179 | 0,9738 | 0,1661 |
| spambase | stump | 0,7866 ± 0,0099 | 0,7066 | 0,0037 |
| spambase | adaboost_ours | 0,9428 ± 0,0055 | 0,9260 | 0,5887 |
| spambase | adaboost_sklearn | 0,9363 ± 0,0056 | 0,9174 | 0,4202 |
| ionosphere | stump | 0,8033 ± 0,0645 | 0,8658 | 0,0010 |
| ionosphere | adaboost_ours | 0,9002 ± 0,0396 | 0,9264 | 0,0692 |
| ionosphere | adaboost_sklearn | 0,9259 ± 0,0343 | 0,9437 | 0,1258 |

AdaBoost tốt hơn một stump đơn lẻ trên cả 3 bộ dữ liệu (tăng khoảng 4,7 đến 15,6 điểm accuracy). Bản tự cài cao hơn scikit-learn trên breast_cancer và spambase (khoảng 0,7 và 0,7 điểm), thấp hơn trên ionosphere (khoảng 2,6 điểm).

### E3. Số vòng T
Chia 70/30 stratified (`random_state=42`), `AdaBoost(n_estimators=500)`, `staged_predict` cho tập train và test. Bảng: `results/e3_rounds.csv`; hình: `results/e3_rounds_<dataset>.png`.

| Dataset | Train err (T=1) | T đầu tiên train err = 0 | Bound T=10 | Bound T=100 | Bound T=500 | Test err T=100 | Test err min (T) | Test err T=500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| breast_cancer | 0,0729 | 21 | 0,0816 | 0,0002 | 5,6e-14 | 0,0409 | 0,0292 (85) | 0,0351 |
| spambase | 0,2022 | không đạt | 0,441 | 0,271 | 0,189 | 0,0579 | 0,0507 (212) | 0,0529 |
| ionosphere | 0,1714 | 38 | 0,345 | 0,0207 | 1,04e-6 | 0,0755 | 0,0566 (323) | 0,0566 |
| hastie | 0,4474 | không đạt | 0,957 | 0,712 | 0,436 | 0,1781 | 0,0914 (488) | 0,0978 |

### E4. Độ sâu bộ học yếu
Chia 70/30 stratified (`random_state=42`), 300 vòng, d = 1, 2, 3. Chạy hai bản: "ours" (AdaBoost của em + cây `src/tree.py`) và "sklearn" (`AdaBoostClassifier(DecisionTreeClassifier(max_depth=d), n_estimators=300, random_state=42)`). Bảng: `results/e4_depth.csv`; hình: `results/e4_depth_<dataset>.png` (liền nét: ours, nét đứt: sklearn).

| Dataset | Bản | Depth | Train err T=300 | Test err T=300 | Test err nhỏ nhất |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | ours | 1 | 0,0000 | 0,0351 | 0,0292 |
| breast_cancer | ours | 2 | 0,0000 | 0,0351 | 0,0292 |
| breast_cancer | ours | 3 | 0,0000 | 0,0351 | 0,0234 |
| breast_cancer | sklearn | 1 | 0,0000 | 0,0409 | 0,0351 |
| breast_cancer | sklearn | 2 | 0,0000 | 0,0292 | 0,0234 |
| breast_cancer | sklearn | 3 | 0,0000 | 0,0351 | 0,0292 |
| spambase | ours | 1 | 0,0398 | 0,0514 | 0,0507 |
| spambase | ours | 2 | 0,0019 | 0,0485 | 0,0463 |
| spambase | ours | 3 | 0,0003 | 0,0514 | 0,0485 |
| spambase | sklearn | 1 | 0,0531 | 0,0594 | 0,0594 |
| spambase | sklearn | 2 | 0,0292 | 0,0434 | 0,0434 |
| spambase | sklearn | 3 | 0,0050 | 0,0442 | 0,0434 |
| ionosphere | ours | 1 | 0,0000 | 0,0755 | 0,0660 |
| ionosphere | ours | 2 | 0,0000 | 0,0660 | 0,0660 |
| ionosphere | ours | 3 | 0,0000 | 0,0472 | 0,0472 |
| ionosphere | sklearn | 1 | 0,0000 | 0,0566 | 0,0283 |
| ionosphere | sklearn | 2 | 0,0000 | 0,0755 | 0,0472 |
| ionosphere | sklearn | 3 | 0,0000 | 0,0660 | 0,0377 |

So sánh khi đã dùng cùng loại bộ học yếu:
- Với cùng độ sâu, hai bản vẫn lệch nhau (tối đa 1,9 điểm, ví dụ ionosphere độ sâu 1: 0,0755 so với 0,0566). Lý do chính là tiêu chí chọn split khác nhau: bản tự cài dùng lỗi 0-1 có trọng số, sklearn dùng Gini.
- Trên breast_cancer, độ sâu 2 cho kết quả tốt nhất ở cả hai bản (cùng 0,0292 ở sklearn, 0,0351 ở ours). Trên spambase, độ sâu 2 tốt nhất (0,0485 ours, 0,0434 sklearn). Trên ionosphere, bản tự cài tốt nhất ở độ sâu 3 (0,0472), sklearn tốt nhất ở độ sâu 1 (0,0566).
- Ở cả hai bản, tăng độ sâu làm lỗi huấn luyện về 0 nhanh hơn (spambase: 0,0003–0,0050 ở độ sâu 3 so với 0,0398–0,0531 ở độ sâu 1), nhưng lỗi test không giảm theo.

### E6. Chọn T bằng tập validation
5 seed (42–46). Mỗi seed: giữ 30% làm test, phần còn lại chia fit/validation 70/30 (stratified). Fit `AdaBoost(n_estimators=500)` trên tập fit; chọn $T^*$ là vòng có lỗi validation nhỏ nhất (ưu tiên vòng nhỏ hơn khi bằng nhau); đo lỗi test tại $T^*$. Bảng: `results/e6_validation.csv`.

| Dataset | T trung bình | Lỗi test tại T* | Lỗi test tại T=100 | Lỗi test tại T=500 |
| --- | --- | --- | --- | --- |
| breast_cancer | 30,8 | 0,0433 | 0,0339 | 0,0339 |
| spambase | 158,6 | 0,0578 | 0,0594 | 0,0585 |
| ionosphere | 41,8 | 0,1094 | 0,0962 | 0,1038 |

Chọn T theo validation không cải thiện lỗi test so với T cố định. Trên breast_cancer và ionosphere, lỗi test tại $T^*$ cao hơn ở T=100; trên spambase thì nhỉnh hơn chút. Tập validation nhỏ (ví dụ ionosphere còn khoảng 74 mẫu: 20% của 70% của 351) nên lỗi validation dao động mạnh và $T^*$ bị chọn quá nhỏ (trung bình 30–42 vòng). Đường lỗi test ở E3 khá phẳng sau giai đoạn giảm đầu, vì vậy T cố định trong khoảng 100–500 ổn định hơn.

### E7. Kiểm định thống kê
5 lần lặp × 5 fold stratified (25 cặp accuracy), 100 vòng cho cả hai bản AdaBoost. Mỗi cặp so trên cùng một fold; dùng kiểm định hạng có dấu Wilcoxon cho hiệu accuracy ghép cặp (mức ý nghĩa 0,05). Bảng: `results/e7_significance.csv`.

| Dataset | So sánh | Lệch accuracy trung bình | Thắng/25 | p-value |
| --- | --- | --- | --- | --- |
| breast_cancer | ours − sklearn | +0,0039 | 11 | 0,0945 |
| breast_cancer | ours − stump | +0,0780 | 25 | 1,2e−05 |
| spambase | ours − sklearn | +0,0050 | 19 | 0,0011 |
| spambase | ours − stump | +0,1566 | 25 | 1,2e−05 |
| ionosphere | ours − sklearn | −0,0142 | 7 | 0,0471 |
| ionosphere | ours − stump | +0,0884 | 23 | 2,0e−05 |

AdaBoost tự cài cao hơn stump đơn lẻ có ý nghĩa ở cả 3 bộ dữ liệu (p < 0,001). So với sklearn: chênh lệch nhỏ nhưng có ý nghĩa thống kê ở spambase (ours cao hơn, p = 0,0011) và ionosphere (sklearn cao hơn, p = 0,0471); ở breast_cancer chưa đủ bằng chứng (p = 0,0945; 8 fold hòa). Kết quả này khớp với E2.


### E5. Nhiễu nhãn
Chia 70/30 stratified, đảo nhãn chỉ trên tập train với tỷ lệ 0%, 5%, 10%, 20% (`flip_labels`), đánh giá trên tập test sạch. 5 seed (42–46), mô hình: stump (cây độ sâu 1 của scikit-learn) và AdaBoost tự cài 100 vòng. Bảng: `results/e5_noise.csv` (accuracy trung bình ± độ lệch chuẩn).

| Dataset | Model | 0% | 5% | 10% | 20% |
| --- | --- | --- | --- | --- | --- |
| breast_cancer | stump | 0,9053 ± 0,0125 | 0,9099 ± 0,0115 | 0,8971 ± 0,0263 | 0,9123 ± 0,0173 |
| breast_cancer | adaboost_ours | 0,9649 ± 0,0074 | 0,9345 ± 0,0086 | 0,9053 ± 0,0175 | 0,8784 ± 0,0217 |
| spambase | stump | 0,7865 ± 0,0043 | 0,7865 ± 0,0043 | 0,7870 ± 0,0052 | 0,7868 ± 0,0057 |
| spambase | adaboost_ours | 0,9438 ± 0,0048 | 0,9347 ± 0,0088 | 0,9272 ± 0,0071 | 0,9214 ± 0,0072 |
| ionosphere | stump | 0,8264 ± 0,0194 | 0,8151 ± 0,0194 | 0,8094 ± 0,0139 | 0,8245 ± 0,0220 |
| ionosphere | adaboost_ours | 0,9170 ± 0,0218 | 0,8774 ± 0,0253 | 0,8679 ± 0,0292 | 0,7962 ± 0,0153 |

## 6. Công việc đã làm
- Cài môi trường ảo `.venv` với `requirements.txt`, tải dữ liệu bằng `python data/download.py` (spambase 4601 dòng, ionosphere 351 dòng).
- Chạy `python -m pytest -q`: 3/3 test đạt (stump khớp brute force, trọng số và chặn lỗi, `flip_labels`).
- Chạy E1, E2; tính tay 3 vòng E1 và đối chiếu với code: khớp hoàn toàn.
- Cài đặt E3, E4, E5, chạy và lưu bảng, hình vào `results/`.
- Cài đặt `src/tree.py` (cây độ sâu giới hạn dùng tiêu chí lỗi 0-1 có trọng số), thêm `weak_learner` và xử lý lật dự đoán khi $e > 0{,}5$ cho `AdaBoost`.
- Chạy lại E4 với cả bản tự cài lẫn scikit-learn; thêm E6 (chọn T bằng validation) và E7 (5×5 fold, kiểm định Wilcoxon); thêm `scipy` vào `requirements.txt`.
- Viết lại báo cáo (mục 1–8), cập nhật README và TODO.
- Chưa làm: commit và push các thay đổi mới; clone lại repo ở thư mục mới để chạy theo README; kiểm tra quyền truy cập của giảng viên và nộp bài.

## 7. Kết luận và hạn chế
Nhận xét:
- AdaBoost tự cài hoạt động đúng: khớp tính tay ở E1, cao hơn stump đơn lẻ rõ rệt ở E2, và gần scikit-learn (chênh lệch trong khoảng 0,7–2,6 điểm accuracy; riêng ionosphere scikit-learn tốt hơn).
- E3: lỗi huấn luyện giảm nhanh và về 0 ở breast_cancer (T=21) và ionosphere (T=38). Trên spambase, lỗi huấn luyện còn 0,0366 ở T=500; dữ liệu có 394 dòng trùng đặc trưng, trong đó 3 nhóm trùng đặc trưng nhưng khác nhãn, nên một phần lỗi không thể sửa bằng stump. Trên hastie, lỗi huấn luyện còn 0,0696 ở T=500: dữ liệu không có mẫu trùng, chặn lỗi vẫn giảm nên cần thêm vòng (hoặc bộ học yếu mạnh hơn). Chặn lỗi luôn nằm trên lỗi huấn luyện và giảm theo T, nhưng rất lỏng sau khi lỗi huấn luyện đã bằng 0 (ví dụ breast_cancer: chặn 5,6e-14 ở T=500). Lỗi test giảm rồi chững lại; ở breast_cancer và hastie lỗi test thấp nhất ở giữa quá trình (T=85 và T=488) rồi hơi tăng nhẹ (0,0351 và 0,0978 ở T=500), tức là nhiều vòng hơn không luôn tốt hơn.
- E4: độ sâu 2 cho lỗi test tốt nhất trên breast_cancer ở cả hai bản và trên spambase ở sklearn; với bản tự cài, spambase tốt nhất ở độ sâu 2 (0,0485) còn ionosphere tốt nhất ở độ sâu 3 (0,0472). Tăng độ sâu làm lỗi huấn luyện về 0 nhanh hơn (spambase: 0,0003 so với 0,0398 ở độ sâu 1) nhưng không giảm lỗi test. Khi cùng độ sâu, bản tự cài và sklearn vẫn lệch nhau tối đa 1,9 điểm do tiêu chí tách khác nhau (lỗi 0-1 so với Gini).
- E5: khi nhiễu tăng, khoảng cách giữa AdaBoost và stump thu hẹp. Ở mức 20% nhiễu, AdaBoost thấp hơn stump trên breast_cancer (0,8784 so với 0,9123) và ionosphere (0,7962 so với 0,8245): AdaBoost tập trung vào các mẫu bị đảo nhãn nên bị nhiễu kéo lệch. Riêng spambase, AdaBoost vẫn hơn stump ở mọi mức nhiễu (0,9214 so với 0,7868 ở 20%), do bộ dữ liệu lớn (4601 mẫu) và nhiều đặc trưng nên nhiễu 20% vẫn còn đủ mẫu đúng để học. Stump gần như không đổi theo mức nhiễu vì nó chỉ chọn một ngưỡng trên một đặc trưng.

- E6: chọn T theo validation không tốt hơn T cố định; lỗi test ở $T^*$ cao hơn T=100 trên breast_cancer (0,0433 so với 0,0339) và ionosphere (0,1094 so với 0,0962). Tập validation nhỏ nên lỗi validation nhiễu, $T^*$ bị chọn quá nhỏ. Đường lỗi test ở E3 khá phẳng sau giai đoạn giảm đầu.
- E7: AdaBoost tự cài cao hơn stump có ý nghĩa ở cả 3 bộ dữ liệu (p < 0,001). So với sklearn: ours cao hơn ở spambase (p = 0,0011), thấp hơn ở ionosphere (p = 0,0471), chưa đủ bằng chứng ở breast_cancer (p = 0,0945).

Hạn chế còn lại:
- E6 cho thấy validation nhỏ chưa đủ ổn định để chọn T; chưa thử lặp nhiều lần chia validation hoặc cross-validation lồng (nested) để chọn T.
- Kiểm định thống kê mới làm cho E2 (E7); các thí nghiệm E3–E6 chưa có kiểm định (E6 có lặp 5 seed nhưng chỉ báo trung bình).
- Bản tự cài chọn split theo lỗi 0-1 có trọng số, scikit-learn dùng Gini; đây là khác biệt thiết kế có chủ ý, không phải lỗi, nhưng làm hai bản cho kết quả khác nhau dù cùng độ sâu.

## 8. Tài liệu tham khảo
1. Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. JCSS 55(1), 119-139.
2. Schapire, R. E. (2013). Explaining AdaBoost. In Empirical Inference, Springer.
3. Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed., chapter 10.
4. scikit-learn, AdaBoostClassifier. https://scikit-learn.org
5. Dữ liệu: xem `data/SOURCES.md`.
6. Bài giảng AdaBoost (CMU 15-451, lec18-experts): https://www.cs.cmu.edu/~15451-f22/lectures/lec18-experts.pdf
7. Bài giảng Multiplicative Weights (Princeton COS 226, spring 2026): https://www.cs.princeton.edu/courses/archive/spring26/cos226/lectures/99MultiplicativeWeights.pdf
8. Nguồn gốc code: khung code ban đầu được tạo với trợ giúp của Claude (Anthropic). Các thí nghiệm E3–E5, phần đánh giá và báo cáo được viết thêm, trong đó có trợ giúp của trợ lý lập trình Freebuff.
