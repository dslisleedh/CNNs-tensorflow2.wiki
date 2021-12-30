<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/Model.jpg" alt>
</p>
<p align = "center">
    <em>Fig. 1 ResNet(36-layers)의 구조</em>
</p>

## 배경  

 잔차 학습을 이용해 굉장히 깊은 구조의 CNN을 제안하며 2015 ImageNet 대회에서 1등함.  

## 목적  

 기존 연구방식은 최대한 안정적, 효율적으로 CNN Model의 size(depth, width)를 키우는 것이었음. CNN Model의 size를 키우는 것은 안정적으로 퀄리티를 증가시켰기 때문임. 하지만 단순히 층을 많이 쌓아 Depth를 증가시킨다고 모델의 성능이 올라가는 것은 아님. 왜나면 gradient가 층을 지나면서 소멸해버리거나 오히려 엄청나게 폭증해버리는 **Vanishing/Exploding Gradients** 문제 때문에 일정 층 이상 쌓는 것이 힘들었기 때문임. Vanishing/Exploding gradients 문제는 weight initialization에 대한 연구와 intermediate normalization layer(=batch normalization)의 등장으로 굉장히 완화됐으며, 10층 이상의 깊은 신경망도 SGD만을 사용해 수렴시킬 수 있을 정도가 됨. 하지만 막상 깊은 신경망을 수렴시키게 되자, 다른 문제가 등장함.  

### Degradation Problem  

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/DegradationProblem.jpg" alt>
</p>
<p align = "center">
    <em>Fig. 2 Train Error(Left) and Test Error(Right) of "Plain" Network </em>
</p>  

 Depth가 늘어날 수록 신경망의 표현력이 좋아지기에 당연히 성능이 좋아져야함. 하지만 Fig. 2에서 보이는 것 처럼 실제로는 Depth가 증가할수록 정확도가 늘어나다, 일정 수준을 넘어가기 시작하면 포화되면서 오히려 정확도가 감소함. Train/Test set 모두에서 error가 높기에 overfit 문제도 아님. 논문에서는 이를 신경망의 한계가 아닌 시스템 최적화의 난이도라고 표현함. 예를 들어 얕은 신경망과, 그 얕은 신경망에 몇개의 층(identity mapping과 얕은신경망에서 가져온 층들)을 추가한 깊은 신경망을 만들자 더 나은 성능을 보였음. 즉 깊은 신경망이 더 나은 답을 찾고 있지 못하거나 현실적인 시간내에 찾지 못한것이지 찾을 능력이 안되는 것이 아님. 논문에서는 깊은 신경망의 학습 난이도를 낮춰 degradation problem을 해결하기 위해 *Deep Residual Learning* framework를 제안함.  

### Deep Residual Learning Framework  

 데이터 x를 mapping할 이상적인 함수를 <img src="https://render.githubusercontent.com/render/math?math=H(x)">가 존재한다 가정해보자. 이전 연구들은 몇개의 Stacked-layer(네트워크 전체가 아니여도 됨)로 <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 찾는 것을 목적으로 했음. 하지만 본 논문에서는 <img src="https://render.githubusercontent.com/render/math?math=H(x)">의 잔차 <img src="https://render.githubusercontent.com/render/math?math=F(x):H(x) - x">를 학습하려 함. 위 <img src="https://render.githubusercontent.com/render/math?math=F(x)">의 식으로 이상적인 매핑함수 <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 변경하면 <img src="https://render.githubusercontent.com/render/math?math=F(x) %2B x">가 되며, stacked-layer는 <img src="https://render.githubusercontent.com/render/math?math=F(x)">만 학습하면 됨. 학습과정에서 reference할 것(<img src="https://render.githubusercontent.com/render/math?math=x ">)이 있으며, <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 근사하는 것 보다 잔차를 0에 가깝게 만드는 것이 당연히 더 쉽기에 당연히 기존 학습보다 난이도가 낮아짐.  

Feed-forward neural net 에서는 x를 1개 이상의 층을 거쳐 나온 결과값에 더해주는 방식(skip-connection)으로 이를 구현했으며, 기존 아키텍쳐에도 쉽게 적용할 수 있고 적용하더라도 추가적인 parameter나 computational complexity가 증가하지 않는 장점이 있다 함.  

**요약 : ResNet은 깊은 신경망이 답을 더 잘 찾을 수 있도록 도와주는 잔차 학습을 차용하여 degradation problem을 해결해 매우 깊은 신경망을 구현함**  

## Key points  

### Identity mapping by shortcut  

<p align = "center">
<img width = "300" src="https://render.githubusercontent.com/render/math?math=\begin{gathered} y_l=F(x_l,\left\{ W_i \right\})%2bx_l \\ x_{l%2b1}=\sigma(y_l) \end{gathered}">  
</p>  
<p align = "center">
    <em>Eqn.(1) Identity mapping when <img src="https://render.githubusercontent.com/render/math?math=dim(x_l) = dim(F(x_l,\left\{ W_i \right\}))"></em>
</p> 

 Feed-forward neural net에서 shortcut으로 identity mapping을 구현한 수식은 Eqn.(1)과 같음. Stacked-layer가 학습하길 바라는 residual mapping은 <img  src="https://render.githubusercontent.com/render/math?math=F(x_l,\left\{ W_i \right\})">임. <img src="https://render.githubusercontent.com/render/math?math=F">의 수식을 stacked-layer가 2층일 때를 예시로 들면, <img src="https://render.githubusercontent.com/render/math?math=F=W_2\sigma(W_1x)">가 됨. 여기선 예시로 2층을 들었지만, <img src="https://render.githubusercontent.com/render/math?math=F">는 flexible하기에 3층 이상으로도 만들 수 있음. 하지만 1층으로 만드는 것은 단순한 linear layer와 다른게 없기에 이득이 없음. <img src="https://render.githubusercontent.com/render/math?math=\sigma">는 ReLU activaion이며, 마지막 층에는 activation을 하지 않는 것을 주의해야함. 그 다음 stacked-layer의 output과 shortcut-connection을 element-wise addition(<img src="https://render.githubusercontent.com/render/math?math=F%2bx">)한 후, 한 번 더 ReLU activation을 함.  
중요한 점은 element-wise addition으로 shortcut이 추가된다는 것인데, <img src="https://render.githubusercontent.com/render/math?math=F">의 input channel과 output channel이 다르면 element-wise addition을 할 수 없음. 이럴 때는 <img src="https://render.githubusercontent.com/render/math?math=W_s">로 shortcut을 linear projection해줘서 차원을 <img src="https://render.githubusercontent.com/render/math?math=F">의 output channel과 똑같이 맞춰준 후 element-wise addition을 함. 이를 수식으로 나타내면 다음 Eqn.(2)와 같음.  

<p align = "center">
<img width = "300" src="https://render.githubusercontent.com/render/math?math=\begin{gathered} y_l=F(x_l,\left\{ W_i \right\})%2bW_sx_l \\ x_{l%2b1}=\sigma(y_l) \end{gathered}">  
</p>  
<p align = "center">
    <em>Eqn.(2) Identity mapping when <img src="https://render.githubusercontent.com/render/math?math=dim(x_l) \neq dim(F(x_l,\left\{ W_i \right\}))"></em>
</p>  

shortcut-connection의 차원을 맞추는 방법은 여러가지를 고려했다함.   
1. Zero padding  
2. Linear projection(<img src="https://render.githubusercontent.com/render/math?math=W_s\in\mathbb{R}^{1\times n}">)  
3. Square matrix(<img src="https://render.githubusercontent.com/render/math?math=W_s\in\mathbb{R}^{m\times n}">)  

 1 < 2 < 3 순으로 성능이 좋으나, 1은 residual connection에서 학습하는 내용이 없다 해석했고, 2만으로도 degradation problem을 해결할 수 있었기에 적은 parameter를 위해 2를 선택했다함.  
또한 output dimension이 같아도 Eqn. (2)처럼 모든 shortcut-connection에 linear projection을 해봤지만, parameter 대비 성능증가가 적었다함.

### Residual Network  

 위의 수식들을 바탕으로 실제 Residual Network를 구현함. 우선 shortcut-connection을 적용할 기반이 되는 plain network의 구조를 먼저 확인해봐야함.  

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/PlainNetwork2.jpg">  
</p>  
<p align = "center">
    <em>Fig. 3 Plain Network(34-layers)의 구조</em>
</p>  

 ResNet은 VGGNet에서 큰 영감을 받았기에 모든 Conv. layer의 커널 사이즈를 3x3으로 고정했으며, 다음과 같이 2가지 design rules를 정함.

1. 같은 feature map size의 Conv. layers는 같은 filter size를 갖는다.  
2. feature map size를 절반으로 줄이면 filter size는 2배가 된다.  

 Downsampling은 한 층을 제외하곤 pooling 대신 strides를 2로 설정한 Conv. layer로 적용했으며, filter size를 작게 설정하고 마지막 층에 global average pooling을 사용했기에 34층이나 쌓았음에도 16층의 VGGNet에 비해 parameter 수가 18%밖에 안됨.  

 위의 Plain network에 shortcut-connection만 추가한 것이 residual network임. Fig. 1을 보면 실선과 점선으로 shortcut-connection이 추가된 것을 볼 수 있음. 실선은 Eqn. (1), 점선은 Eqn. (2)에 대응하며, 앞서 설명하였듯이 일반적으론 실선을 사용하고 shortcut-connection과 stacked-layer의 dimension이 일치하지 않을 때 점선이 사용함.  

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/PlainVSResnet.jpg">  
</p>  
<p align = "center">
    <em>Fig.4 Plain network(좌)와 Residual network(우)의 성능 차이</em>
</p>  

 Plain network와 residual network의 성능을 비교한 결과는 Fig.4와 같음. 상대적으로 얕은 18층의 network끼리 비교하면 plain network와 residual network의 성능차이가 크게 나지 않음. SGD만으로도 충분히 수렴 가능한 난이도이기 때문. 하지만 **상대적으로 깊은 34층의 network를 보면, plain network는 18층의 network보다 train/validation error가 모두 높은데 반해 residual network는 18층의 network보다 34층 network의 train/validation error가 모두 낮음** 

### Deep Bottleneck Architectures  

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/BuildingBlocks.jpg">  
</p>  
<p align = "center">
    <em>Fig.5 ResNet34(좌)와 ResNet50(우)의 building block</em>
</p>  

 Residual network를 매우 깊게 쌓기 위해 building block을 bottleneck 구조로 약간 변경한 것임. Bottleneck 구조는 parameter를 줄이는 것이 주 목적임. Fig.5의 오른쪽 구조를 보면 1x1 커널로 256채널의 input을 64채널로 축소한 뒤 3x3 커널을 적용하고 다시 1x1커널을 이용, 256차원으로 복구한 뒤 shortcut-connection과 element-wise addition함. 각 block의 parameter를 계산해 보면  

|Stage (input dims)|3x3 only  building block(ResNet34)|bottleneck block(ResNet50)|
|---|---|---|
|**2** (64dims / 256dims)|<img src="https://render.githubusercontent.com/render/math?math=%5cbegin%7balign*%7d%0d%0aP_c+%26%3d+(3%5ctimes+3%5ctimes+64%5ctimes+64)+%2b+(3%5ctimes+3%5ctimes+64%5ctimes+64)+%5c%5c%0d%0a%26%3d+2(36%2c864)+%5c%5c%0d%0a%26%3d+73%2c728%0d%0a%5cend%7balign*%7d">|<img src="https://render.githubusercontent.com/render/math?math=%5cbegin%7balign*%7d%0d%0aP_c+%26%3d+(1%5ctimes+1%5ctimes+256%5ctimes+64)+%2b+(3%5ctimes+3%5ctimes+64%5ctimes+64)+%2b+(1%5ctimes+1%5ctimes+64%5ctimes+256)+%5c%5c%0d%0a%26%3d+2(16%2c384)+%2b+(36%2c864)+%5c%5c%0d%0a%26%3d+69%2c632+%5c%5c%0d%0a%5cend%7balign*%7d">|
|**4** (512dims / 2048dims)|<img src="https://render.githubusercontent.com/render/math?math=%5cbegin%7balign*%7d%0d%0aP_c+%26%3d+(3%5ctimes+3%5ctimes+512%5ctimes+512)+%2b+(3%5ctimes+3%5ctimes+512%5ctimes+512)+%5c%5c%0d%0a%26%3d+2(2%2c359%2c296)+%5c%5c%0d%0a%26%3d+4%2c718%2c592+%5c%5c%0d%0a%5cend%7balign*%7d">|<img src="https://render.githubusercontent.com/render/math?math=%5cbegin%7balign*%7d%0d%0aP_c+%26%3d+(1%5ctimes+1%5ctimes+2048%5ctimes+512)+%2b+(3%5ctimes+3%5ctimes+512%5ctimes+512)+%2b+(1%5ctimes+1%5ctimes+512%5ctimes+2048)+%5c%5c%0d%0a%26%3d+2(1%2c048%2c576)+%2b+(2%2c359%2c296)+%5c%5c%0d%0a%26%3d+3%2c407%2c872+%5c%5c%0d%0a%5cend%7balign*%7d">|  

<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/ResNetParameters.jpg">  
</p>  
<p align = "center">
    <em>Fig.6 ResNet의 parameter 및 hyperparameter</em>
</p>  

Bottleneck block이 4배나 더 많은 공간정보(channel)을 다루고 하나의 block에 더 많은 레이어가 들어가있지만, 오히려 parameter의 수가 적은 것을 볼 수 있음. 물론 Eqn.(2)의 linear projection(<img src="https://render.githubusercontent.com/render/math?math=W_s">)이나 마지막의 분류기의 FFN Layer때문에 더 많은 parameter를 갖긴함. Fig.6을 확인하면 ResNet50이 ResNet34보다 같은 블록 갯수에 레이어가 16개나 많지만 parameter 개수는 <img src="https://render.githubusercontent.com/render/math?math=2\times 10^8">개 밖에 차이나지 않음.
<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/BuildingBlocks.jpg">  
</p>  
<p align = "center">
    <em>Fig.7 ResNet의 error rate</em>
</p>  

Fig.7을 확인하면 증가한 parameter 갯수에 비해 엄청난 성능 증가율을 보여주고 있음.   
ResNet34-A는 shortcut-connection의 차원을 zero padding으로 맞춰서 shortcut-connection에 parameter를 하나도 소모하지 않은 것이고, ResNet34-B는 차원을 늘릴때만 linear projection을, ResNet34-C는 모든 shortcut-connection에 linear projection을 한 것임. 앞에서 언급했듯이 성능 증가폭에서 B가 가장 합리적이여서 B를 선택함.  

## Identity Mappings in Deep Residual Networks  

**여기서부턴 ResNet 논문이 아닌 Residual network를 연구한 추가적인 논문임.** ResNet 논문 하나만 보고 넘어갈려 했지만, 이후 residual learning의 발달에 큰 영향을 줬기에 같이 리뷰함. 해당 논문에서 설명하는 것은 2개로 요약할 수 있음.

1. Residual learning이 잘 되게 수학적으로 풀어봄  
2. 1에 기반해 더 나은 Residual learning 제안  

우선 1번부터 확인해봄. 앞에서 본 shortcut-connection을 사용하는 stacked-layer를 *"Residual Units"* 라고 정의한 후 이를 수식으로 나타낸다면 다음 Eqn.(3)과 같이 나옴.  

<p align = "center">
<img width = "300" src="https://render.githubusercontent.com/render/math?math=\begin{gathered} y_l = h(x_l) %2b F(x_l, W_l), \\ x_{l%2b1} = f(y_l) \end{gathered}">  
</p>  
<p align = "center">
    <em>Eqn.(3) Residual Units</em>
</p>  

<img src="https://render.githubusercontent.com/render/math?math=x_l">이 <img src="https://render.githubusercontent.com/render/math?math=l">번째 층의 input일 때, <img src="https://render.githubusercontent.com/render/math?math=W_l">은 <img src="https://render.githubusercontent.com/render/math?math=l">층의 parameter이며, <img src="https://render.githubusercontent.com/render/math?math=F">는 residual function, <img src="https://render.githubusercontent.com/render/math?math=f">는 ReLU activation이고, 마지막으로 <img src="https://render.githubusercontent.com/render/math?math=h">는 identity mapping임.  

만약 <img src="https://render.githubusercontent.com/render/math?math=f">를 ReLU가 아닌 identity mapping으로 만든다면 <img src="https://render.githubusercontent.com/render/math?math=x_{l%2b1}\equiv y_l">이기에 Eqn.(3)을 다음과 같이 쓸 수 있음.  

<p align = "center">
<img width = "300" src="https://render.githubusercontent.com/render/math?math=x_{l%2b1}=x_l%2bF(x_l,W_l)">  
</p>  
<p align = "center">
    <em>Eqn.(4) Residual Units when <img src="https://render.githubusercontent.com/render/math?math=f"> is identity mapping</em>
</p>  

이를 얕은 <img src="https://render.githubusercontent.com/render/math?math=l">층에 대한 깊은 <img src="https://render.githubusercontent.com/render/math?math=L">층의 식으로 일반화하면 

<p align = "center">
<img width = "300" src="https://render.githubusercontent.com/render/math?math=\displaystyle x_L=x_l%2b\sum_{k=l}^{L%2D1} F(x_i,W_i)">  
</p>  
<p align = "center">
    <em>Eqn.(5) Generalized Residual Units </em>
</p>  

이런식으로 식이 완성됨. 즉 기존의 식은 input에 다음 층들이 계속 곱해지는 형태였으나, <img src="https://render.githubusercontent.com/render/math?math=f">를 identity mapping으로 바꿈으로써 단순히 input에 **각 층들이 더해지는 형태**가 됨. 이런 형태의 장점은 backpropagation할 때 나타남. Loss function을 <img src="https://render.githubusercontent.com/render/math?math=\epsilon">이라 표기할 때,  

<p align = "center">
<img width = "600" src="https://render.githubusercontent.com/render/math?math={{\partial\epsilon}\over{\partial x_l}} = {{\partial\epsilon}\over{\partial X_L}}{{\partial X_L}\over{\partial x_l}}={{\partial\epsilon}\over{\partial X_L}}(1%2b{{\partial}\over{\partial x_l}}\displaystyle\sum_{i=l}^{L%2D1}F(x_i,W_i))">  
</p>  
<p align = "center">
    <em>Eqn.(6) Derivative of loss function </em>
</p>  

Eqn.(6)에서 gradient vanishing이 일어나려면 미니배치들의 모든 샘플의 <img src="https://render.githubusercontent.com/render/math?math={{\partial}\over{\partial x_l}}\sum_{i=l}^{L-1}F">이 -1이 되어야 하는데 그럴 가능성은 매우 희박함. 그러기에 **weights를 굉장히 작게 initialize해도 gradient vanishing이 발생하지 않음.** <img src="https://render.githubusercontent.com/render/math?math=h">가 identity mapping이여야 하는 이유도 linear projection과 비교하며 설명하나, gradient vanishing이 발생하는 이유와 같고 <img src="https://render.githubusercontent.com/render/math?math=f">로 실험한 constant scaling, exclusive gating, shortcut-only gating, dropout 모두 identity mapping보다 높은 train error를 보였기에 오히려 degradation problem을 유발한다 정도만 알고가면 될꺼같아서 넘김.  

논문의 나머지 부분은 앞에서 얻은 내용들을 바탕으로 <img src="https://render.githubusercontent.com/render/math?math=F">(residual mapping)의 순서를 어떻게 조정하여 최상의 성능을 이끌어낼 수 있는가임.

작성중