# Supplementary Tables S1 & S2: F1-Score by Condition

Values are `mean (SD)` across n = 75 matched evaluation units (25 repeated 5-fold CV splits × 3 MAR masks, 20% target missingness). MICE uses M = 5 imputations with probability pooling before applying classification thresholds (0.50 for predicted probabilities; 0.0 for RBF-SVM decision-function scores).

## Supplementary Table S1: Wisconsin Diagnostic Breast Cancer (WBCD)

| Classifier | Imputation | No scaling | Standard | Robust |
| --- | --- | --- | --- | --- |
| Logistic regression | Mean | 0.9331 (0.0261) | 0.9633 (0.0197) | 0.9624 (0.0177) |
| Logistic regression | Median | 0.9328 (0.0257) | 0.9639 (0.0190) | 0.9609 (0.0186) |
| Logistic regression | MICE | 0.9342 (0.0255) | 0.9673 (0.0164) | 0.9686 (0.0153) |
| Random forest | Mean | 0.9437 (0.0253) | 0.9435 (0.0253) | 0.9435 (0.0253) |
| Random forest | Median | 0.9439 (0.0243) | 0.9441 (0.0241) | 0.9439 (0.0243) |
| Random forest | MICE | 0.9454 (0.0251) | 0.9454 (0.0251) | 0.9456 (0.0251) |
| RBF-SVM | Mean | 0.8774 (0.0265) | 0.9600 (0.0203) | 0.9538 (0.0219) |
| RBF-SVM | Median | 0.8775 (0.0264) | 0.9590 (0.0194) | 0.9513 (0.0225) |
| RBF-SVM | MICE | 0.8194 (0.0404) | 0.9140 (0.0277) | 0.9188 (0.0320) |

## Supplementary Table S2: Pima Indians Diabetes

| Classifier | Imputation | No scaling | Standard | Robust |
| --- | --- | --- | --- | --- |
| Logistic regression | Mean | 0.5222 (0.0574) | 0.5665 (0.0575) | 0.5653 (0.0574) |
| Logistic regression | Median | 0.5207 (0.0620) | 0.5633 (0.0580) | 0.5636 (0.0588) |
| Logistic regression | MICE | 0.5235 (0.0589) | 0.5632 (0.0570) | 0.5623 (0.0570) |
| Random forest | Mean | 0.5874 (0.0537) | 0.5870 (0.0560) | 0.5896 (0.0543) |
| Random forest | Median | 0.5978 (0.0569) | 0.5980 (0.0534) | 0.5980 (0.0539) |
| Random forest | MICE | 0.5885 (0.0551) | 0.5883 (0.0541) | 0.5886 (0.0550) |
| RBF-SVM | Mean | 0.4485 (0.0807) | 0.5581 (0.0576) | 0.4699 (0.1469) |
| RBF-SVM | Median | 0.4548 (0.0801) | 0.5539 (0.0618) | 0.0930 (0.0683) |
| RBF-SVM | MICE | 0.4839 (0.0582) | 0.5686 (0.0551) | 0.5658 (0.0560) |
