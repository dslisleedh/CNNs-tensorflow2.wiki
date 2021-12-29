<p align = "center">
    <img src="https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/4ResNet/src/Model.jpg" alt>
</p>
<p align = "center">
    <em>Fig1. ResNet(36-layers)의 구조</em>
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
    <em>Fig2. Train Error(Left) and Test Error(Right) of "Plain" Network </em>
</p>  

Depth가 늘어날 수록 신경망의 표현력이 좋아지기에 당연히 성능이 좋아져야함. 하지만 Fig.2에서 보이는 것 처럼 실제로는 Depth가 증가할수록 정확도가 늘어나다, 일정 수준을 넘어가기 시작하면 포화되면서 오히려 정확도가 감소함. Train/Test set 모두에서 error가 높기에 overfit 문제도 아님. 논문에서는 이를 신경망의 한계가 아닌 시스템 최적화의 난이도라고 표현함. 예를 들어 얕은 신경망과, 그 얕은 신경망에 몇개의 층(identity mapping과 얕은신경망에서 가져온 층들)을 추가한 깊은 신경망을 만들자 더 나은 성능을 보였음. 즉 깊은 신경망이 더 나은 답을 찾고 있지 못하거나 현실적인 시간내에 찾지 못한것이지 찾을 능력이 안되는 것이 아님. 논문에서는 깊은 신경망의 학습 난이도를 낮춰 degradation problem을 해결하기 위해 *Deep Residual Learning* framework를 제안함.  

### Deep Residual Learning Framework  

데이터 x를 mapping할 이상적인 함수를 <img src="https://render.githubusercontent.com/render/math?math=H(x)">가 존재한다 가정해보자. 이전 연구들은 몇개의 Stacked-layer(네트워크 전체가 아니여도 됨)로 <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 찾는 것을 목적으로 했음. 하지만 본 논문에서는 <img src="https://render.githubusercontent.com/render/math?math=H(x)">의 잔차 <img src="https://render.githubusercontent.com/render/math?math=F(x):H(x) - x">를 학습하려 함. 위 <img src="https://render.githubusercontent.com/render/math?math=F(x)">의 식으로 이상적인 매핑함수 <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 변경하면 <img src="https://render.githubusercontent.com/render/math?math=F(x) %2B x">가 되며, stacked-layer는 <img src="https://render.githubusercontent.com/render/math?math=F(x)">만 학습하면 됨. 학습과정에서 reference할 것(<img src="https://render.githubusercontent.com/render/math?math=x ">)이 있으며, <img src="https://render.githubusercontent.com/render/math?math=H(x)">를 근사하는 것 보다 잔차를 0에 가깝게 만드는 것이 당연히 더 쉽기에 당연히 기존 학습보다 난이도가 낮아짐.  

Feed-forward neural net 에서는 x를 1개 이상의 층을 거쳐 나온 결과값에 더해주는 방식(skip-connection)으로 이를 구현했으며, 기존 아키텍쳐에도 쉽게 적용할 수 있고 적용하더라도 추가적인 parameter나 computational complexity가 증가하지 않는 장점이 있다 한다.  

**요약 : ResNet은 깊은 신경망이 답을 더 잘 찾을 수 있도록 도와주는 잔차 학습을 차용하여 degradation problem을 해결해 매우 깊은 신경망을 구현함**  

## Key points  

### Identity mapping by shortcut  

<p align = "center">
<img width = "250" height = "150" src="https://render.githubusercontent.com/render/math?math=\begin{matrix}y_l=F(x_l,\left\{ W_i \right\})%2bx_l, \\ x_{l%2b1}=f(y_l) \end{matrix}">  
</p>