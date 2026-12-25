# Thử nghiệm AdaBoost

## 1. Giới thiệu
TODO

## 2. Cơ sở lý thuyết
TODO: công thức và ký hiệu theo bài giảng.

## 3. Cài đặt
TODO: `src/stump.py`, `src/adaboost.py`, các quyết định đã chọn.

## 4. So sánh cài đặt với bài giảng
| Điểm so sánh | Bài giảng | Cài đặt của em | scikit-learn |
| --- | --- | --- | --- |
| Hệ số alpha | TODO | 1/2 ln((1-e)/e) | ln((1-e)/e) * learning_rate |
| Chọn stump | TODO | Lỗi có trọng số nhỏ nhất | Cây độ sâu 1, tách theo Gini |
| Cập nhật trọng số | TODO | Công thức mũ, chuẩn hoá | Tăng trọng số mẫu sai, chuẩn hoá |
| Điều kiện dừng | TODO | Đủ T vòng, e = 0 hoặc e >= 0.5 | Đủ T vòng hoặc khớp hoàn toàn |

## 5. Thí nghiệm
### E1. Kiểm tra bằng tính tay
### E2. So sánh mô hình
### E3. Số vòng T
### E4. Độ sâu bộ học yếu
### E5. Nhiễu nhãn

## 6. Công việc đã làm
TODO

## 7. Kết luận và hạn chế
TODO

## 8. Tài liệu tham khảo
1. Freund, Y., Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. JCSS 55(1), 119-139.
2. Schapire, R. E. (2013). Explaining AdaBoost. In Empirical Inference, Springer.
3. Hastie, T., Tibshirani, R., Friedman, J. (2009). The Elements of Statistical Learning, 2nd ed., chapter 10.
4. scikit-learn, AdaBoostClassifier. https://scikit-learn.org
5. Dữ liệu: xem `data/SOURCES.md`.
6. Nguồn gốc code: khung code ban đầu được tạo với trợ giúp của Claude (Anthropic). TODO: ghi thêm nguồn khác nếu dùng.
