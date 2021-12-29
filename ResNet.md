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
1. Zero-padding을 하여 dimension을 맞춰줌  
2. Linear projection(<img src="https://render.githubusercontent.com/render/math?math=W_s\in\mathbb{R}^{n\times1}">)  
3. Square matrix(<img src="https://render.githubusercontent.com/render/math?math=W_s\in\mathbb{R}^{n\times m}">)  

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

위의 Plain network에 shortcut-connection만 추가한 것이 residual network임. Fig. 1을 보면 실선과 점선으로 shortcut-connection이 추가된 것을 볼 수 있음. 실선은 Eqn. (1), 점선은 Eqn. (2)에 대응함.

작성중