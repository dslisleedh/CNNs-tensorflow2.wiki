<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/3Inception/src/InceptionV1(GoogLeNet)/Model2.jpg" alt>
</p>
<p align = "center">
    <em>Fig1. InceptionV1(GoogLeNet) 구조</em>
</p>

## 배경

[Network-In-Network](https://arxiv.org/abs/1312.4400)와 [Provable Bounds for Learning Some Deep Representation](https://arxiv.org/abs/1310.6343)에서 제안된 모델 생성 알고리즘을 이용해, 효율적이면서도 깊은 구조의 CNN model을 만들어 2014 ImageNet 대회에서 VGGNet을 꺾고 우승함.

## 목표  

이전의 CNN model의 발전은 주로 size를 키우는 방향으로 발전됐음. Size는 depth(네트워크의 깊이)와 width(한 레벨에 사용되는 unit의 수)를 의미하며, size를 키우는 것만으로도 안정적으로 모델의 퀄리티를 높일 수 있음. 하지만 size를 키우는 것은 두가지 부작용이 존재함.

1. Overfitting  
모델이 커질수록 overfit되기 쉬워지기에, 더 많은 데이터를 요구하게됨. 하지만 label의 품질이나, label하는데 필요한 자금 등에서 제약을 받는 경우가 생김.

2. Increased use of computational source  
더 많은 데이터를 처리해야하고 한 번의 예측을 할 때 더 많은 연산을 해야 하나, 대부분의 상황에서 Computational budget은 유한하기에 문제가 됨. (최근에 굉장히 많이 느끼는중)  

이 두 가지 방식은 AlexNet에서 사용한 완전 연결된 구조 대신, sparsely하게 연결된 구조를 사용함으로 해결 가능함. [Provable Bounds for Learning Some Deep Representation](https://arxiv.org/abs/1310.6343)에서 제안된 모델 생성방식("sparse deep neural net의 optimal network topology는 마지막 층 활성화 값의 상관계수를 이용해 만들 수 있다." 라는데 아직 논문을 안봐서 정확히 어떤 의미인지는 모르겠음. 나중에 수정할 예정.)을 이용해 최적의 sparse network를 만들 것임.  
하지만 현대의 CPU와 GPU의 경우 dense한 행렬에서 계산을 더 빠르게 하기에(GPU에서 더욱 차이가 큼) Sparse matrix를 사용하려는 것이 100배나 연산량을 줄여준다 해도 실제 연산에선 차이나지 않을수도 있음. 그러기에 많은 spase matrix에 대한 많은 논문에서 state-of-the-art의 성능을 보인다고 제안하는 sparse matrix를 clustering하여 dense submatrices로 만들어 연산하는 방식으로 구현함.

**요약하자면 InceptionV1(GoogLeNet)의 목적은 overfit을 방지하며 연산의 효율성을 높이기 위해 dense한 component로 이뤄지며 sparse하게 연결된 깊은 구조의 만드는 것임.**

## Key points  

### Inception module  
<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/3Inception/src/InceptionV1(GoogLeNet)/Inception.jpg" alt>
</p>

작성중

### Auxiliary classifier  

Fig1.에 잘보면 노란색의 분기된 분류기들을 볼 수 있음. 깊은 구조의 신경망에서 주 문제는 gradient를 효율적으로 모든 레이어에 흘려주는 것임. 연구 중 network의 middle stage의 output들이 굉장히 discriminative하다는 것을 발견했기에, lower layer에 더 많은 gradient를 흘려주려는 목적으로 각 inception stage 뒤(3b, 4e)에 q분류기를 추가적으로 달아줌. Training동안 loss의 30%정도로 사용하고, Training이 끝난 후에는 제거함.  

## 이해 안가는 부분  

### Number of params in Conv. layer
![params](https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/3Inception/src/InceptionV1(GoogLeNet)/params.jpg)  

Parameter 수를 구하는 방법 :  
<img src="https://render.githubusercontent.com/render/math?math=W_c=K_{height}\times K_{width}\times C_{in}\times C_{out}">  
<img src="https://render.githubusercontent.com/render/math?math=B_c=C_{out}">  
<img src="https://render.githubusercontent.com/render/math?math=P_c=W_c%2BB_c">  
해당 방법으로 구해보면 9472개가 나오는데 논문에서는 2.7k라 표기되어있음. TF2 Keras로 확인해봐도 9472개인데 왜?