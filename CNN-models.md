# AlexNet

![https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/1AlexNet/src/Model.jpg?raw=true](https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/1AlexNet/src/Model.jpg?raw=true)

## 배경

처음으로 CNN을 사용해 다른 방법들을 제치고 ImageNet 대회에서 엄청난 차이로 우승함. 

## Points

### ReLU

이전의 CNN에서 일반적으로 사용한 Sigmoid(<img src="https://render.githubusercontent.com/render/math?math=(1%2Be^{-x})^{-1}">)나 tanh(<img src="https://render.githubusercontent.com/render/math?math=(e^x%2De^{-x})/(e^x%2Be^{-x})">)와 같은 활성화 함수는 학습이 진행됨에 따라 모델이 포화되면서 학습이 느려짐. 이에 똑같은 nonlinear 활성화 함수지만 절반을 0으로 만들어 포화 문제를 해결해주는 ReLU(<img src="https://render.githubusercontent.com/render/math?math=max(0, x)">)를 사용함.  

<p align = "center">
    <img width = "500" height = "400" src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/1AlexNet/src/ReLUtanh.jpg?raw=true#" alt>
</p>
<p align = "center">
    <em>ReLU를 썼을 때와 tanh을 썼을 때 학습속도 차이</em>
</p>
  
### Local Response Normalization

인접한 커널의 값들로 정규화 하는 것. 즉 하나의 커널이 강하게 활성화된다면, 주변 커널들은 상대적으로 영향력이 낮아지게됨. 실제 뉴런에서 영감을 받았다함.

### Overlapping Pooling

전통적으론 pool size<img src="https://render.githubusercontent.com/render/math?math=(k , k)">와 stride<img src="https://render.githubusercontent.com/render/math?math=(s , s)">의 크기를 같게(<img src="https://render.githubusercontent.com/render/math?math=k = s">)만들어서 각각의 pooling unit이 겹치지 않게 했지만, AlexNet에서는 pool size를 stride보다 크게(<img src="https://render.githubusercontent.com/render/math?math=k > s">)만들어서 겹치는 부분이 생기게함.


# VGGNet

<p align = "center">
    <img src="https://raw.githubusercontent.com/blurred-machine/Data-Science/master/Deep%20Learning%20SOTA/img/network.png" alt>
</p>
<p align = "center">
    <em>논문에 모델 구조 그림이 없어 https://www.kaggle.com/blurredmachine/vggnet-16-architecture-a-complete-guide 에서 가져옴</em>
</p>

## 배경

3x3 커널 사이즈만 사용한 깊은 구조의 모델을 제안하여 2014 ImageNet 대회에서 준우승

## Points

### Removed LRN

AlexNet에서 사용한 LRN이 성능에 좋은 영향을 주지 못하며 Parameter만 추가하기에 사용하지 않음

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/2VGGNet/src/LRNuseless.jpg" alt>
</p>
<p align = "center">
    <em>Fig1. LRN을 사용하지않은 모델(A)와 사용한모델(A-LRN)의 성능 차이</em>
</p>

### Succesive 3x3 Kernel
<p align = "center">
    <img src="https://media.vlpt.us/images/snoop2head/post/987a17f1-f2f4-4e91-9582-075dcf496486/Screen-Shot-2018-04-17-at-5.32.45-PM.png" alt>
</p>
<p align = "center">
    <em>Fig2. 연속된 2개의 3x3 kernel로 5x5 kernel과 같은 범위를 봄. https://velog.io/@snoop2head/VGGNet-Paper-Reading</em>
</p>
이전에 사용한 모델들은 큰 kernel size(논문에선 7x7 사이즈를 예로 들음)를 가진 Convolution layer 뒤에 Pooling layer를 붙여 사용했음.   

VGGNet의 논문에서는 방향성을 확인할 수 있는 가장 작은 사이즈인 3x3 kernel을 연속적으로 3개 배치한 뒤 Pool함으로써 7x7kernel과 똑같은 범위를 볼 수 있고(Fig2) 7x7커널에 비해 2가지 장점이 있다 주장함.  

1. **더 많은 활성화 함수**  
7x7 Conv. -> Maxpool을 하면 활성화 함수가 한 번 사용됨. 반대로 3x3 Conv -> 3x3 Conv -> 3x3 Conv -> Maxpool을 하면 활성화 함수가 세 번 사용되기 때문에 더 판별을 잘 할 수 있다고 함.

2. **더 적은 parameter 수**  

  7x7 커널 1개 : <img src="https://render.githubusercontent.com/render/math?math=7^2C^2=49C^2">  
  3x3 커널 3개 : <img src="https://render.githubusercontent.com/render/math?math=3(3^2C^2)=27C^2">  


추가적으로 1x1 kernel도 언급되어 있긴 하나 1x1 kernel을 사용한 모델이 같은 크기의 3x3 kernel만 사용한 모델보다 성능도 낮고 InceptionV1(GoogleNet)에서 설명하는 것이 더 적합해 보여서 여기선 넘김.  