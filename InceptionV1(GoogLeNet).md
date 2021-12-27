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
 하지만 현대의 CPU와 GPU의 경우 dense matrix에서 계산을 더 빠르게 하기에(GPU에서 더욱 차이가 큼) sparse matrix를 사용함으로써 100배나 연산량을 줄인다 해도 실제 연산 속도가 차이나지 않을수도 있음. 그러기에 sparse matrix에 대한 많은 논문에서 state-of-the-art의 성능을 보인다며 제안하는 sparse matrix를 clustering하여 dense submatrices로 만들어 연산하는 방식으로 sparse matrix 연산을 가속함.

**요약하자면 InceptionV1(GoogLeNet)의 목적은 dense component로 이뤄지며 sparsely connected된 깊은 구조의 신경망을 만드는 것임.**

## Key points  

### 1x1 Kernel Convolution  
<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/3Inception/src/InceptionV1(GoogLeNet)/NIN.PNG" alt>
</p>
<p align = "center">
    <em>Fig2. NIN에서 제안하는 MLPConv. layer 구조</em>
</p>
[Network-In-Network](https://arxiv.org/abs/1312.4400)(후술 시 NIN으로 표기)에서 제안된 방식. 기존의 Conv. layer는 GLM과 같음. 즉 dataset이 선형 분류가 가능해야 잘 동작하나, 실제 데이터셋은 non-linear manifold로 구성된 경우가 많음. 이에 NIN에서는 Conv. layer뒤에 MLP를 추가해서 비선형으로 한번 더 근사함. 본 논문에서는  1x1 kernel로 이를 구현함(3차원의 데이터(H, W, C)를 2차원(H*X, C)로 변환한 뒤 MLP로 근사하는것과 그냥 3차원 데이터를 1x1 kernel Conv. layer로 근사하는 것은 동일함.).   
Input(이미지)와 가까운 저층의 Convolution unit은 input의 특정 region에 집중되기에, 그 뒤에 1x1 kernel Conv. layer를 붙여 하나의 region내에 존재하는 여러가지 cluster를 풀어줌. 

### Inception module  
<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/3Inception/src/InceptionV1(GoogLeNet)/Inception.jpg" alt>
</p>
<p align = "center">
    <em>Fig3. Inception module 구조</em>
</p>

Inception의 구조는 4가지 path로 구성됨. 각각의 Conv. path는 patch-alignment issue(짝수 커널을 사용하면 중앙을 정의해야 하는 문제라는데 논문에서 설명된게아니라 잘 모르겠음) 때문에 편의상 1x1, 3x3, 그리고 5x5 세가지 커널로 구성했으며, pooling이 CNN에서 좋은 성능을 내는데 필수적으로 사용되기에 pooling path도 추가함. 각각 path의 filter 수는 앞서 말한 논문으로 최적화하나, 고층에서는 추상적인 특징을 잡기에 고층으로 갈 수록 3x3과 5x5 커널의 filter 비율이 늘어나야함.  

| |1x1|3x3|5x5|
|--|--|--|--|
|계산비용|<img src="https://render.githubusercontent.com/render/math?math=1\times 1\times C_{in}\times C_{out}=C_{in}C_{out}">|<img src="https://render.githubusercontent.com/render/math?math=3\times 3\times C_{in}\times C_{out}=9C_{in}C_{out}">|<img src="https://render.githubusercontent.com/render/math?math=5\times 5\times C_{in}\times C_{out}=25C_{in}C_{out}">|  
<p align = "center">
    <em>Tab2. Kernel size 별 parameter 수(Bias 제외)</em>
</p>

하지만 3x3와 5x5커널은 Tab2.에서 보이듯이 filter 수를 1만 늘려도 1x1 kernel에 비해서 parameter 숫자가 9 ~ 25배 증가함. 즉 계산 비용이 크기 때문에 filter를 늘리는 것이 부담되고 그렇다고 filter를 줄이자니 bottleneck이 발생할 것임. 또한 이전 channel의 수도 영향을 미치기에 이전 Inception module에서 나온 output, 즉 4개의 path를 concat한 큰 channel을 그냥 넣으면 계산상으로 매우 비효율적임. 그래서 3x3, 5x5 kernel Conv. layer 앞에 Demension reduction 목적으로 1x1 kernel Conv. layer를 추가함. 물론 ReLU로 한번 더 근사해주는 목적도 있음. Maxpool layer 뒤에도 같은 목적으로 1x1 kernel Conv. layer를 붙임.  

### Global average pooling before Classifier  

분류기 앞에서 feature map을 flatten을 한 뒤 MLP를 쌓는 것 보다 Global average pooling을 한 뒤 MLP를 쌓는 것이 성능이 좋다고 앞의 NIN 논문에서 제안됨. 실제로 VGGNet을 보면 parameter의 90% 이상이 Fully-Connected layer에 위치하는 것을 볼 수 있음. 이는 overfit을 유발하기 굉장히 쉽기에 GAP로 parameter를 대폭 줄인 것이며, Inception도 이를 차용함. GAP를 사용하더라도 Dropout을 넣는 것은 필수적임.  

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

## 헷갈리기 쉬운 부분

### Exists of LRN  

VGGNet에서는 LRN을 사용하지 않았지만, InceptionV1에서는 LRN을 저층에서 사용함.