# AlexNet

![https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/1AlexNet/src/Model.jpg?raw=true](https://github.com/dslisleedh/CNNs-tensorflow2/blob/main/1AlexNet/src/Model.jpg?raw=true)

## 요약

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