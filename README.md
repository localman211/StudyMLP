# MLP(Multi-Layer Perceptron) 구현

PyTorch를 사용한 4층 퍼셉트론 모델을 구현, 깔끔한 예제 데이터 California Housing에 적용해본 스터디 프로젝트입니다.
---

## 프로젝트 구조
```
.
├── loss(MLP).png
├── main.py
└── MLP.py
```
---

## 학습 결과
- Loss per Epoch
    ![Loss Graph](./loss(MLP).png)

* 첫 시도는 이차함수였음
** ReLU, Epoch=1000, lr=0.001로 시도했음. 완만하며, Loss값이 5~7 사이로 진동. 더는 수렴하지 않음
** tanh으로 시도했으나 S자만 그릴 뿐 적합하지는 않음

* 두번째 시도가 California Housing이었음
** 그대로 이어 tanh으로 시도했고 소수점 5자리~7자리정도를 진동하며 수렴
** Epoch=100, lr=0.01로 바꿔 실험해봤으며, 결과적인 Loss 값은 이전 Epoch이 더 좋았음
