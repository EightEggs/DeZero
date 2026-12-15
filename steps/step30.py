# 高阶导数（准备篇）

## 回顾目前 Variable 和 Function 的实现，Variable 只保存了数据和梯度，而 Function 保存了前向计算的逻辑和反向传播的逻辑
## 计算的连接是在 Function 类的 __call__ 方法中实现的，Variable 的 creator 属性指向了创建它的 Function 对象，而 Function 的 outputs 属性保存了它的输出 Variable 对象
## 正向传播和反向传播的具体计算是在继承 Function 的子类中实现的，forward 方法实现了正向传播的计算逻辑，而 backward 方法实现了反向传播的计算逻辑
