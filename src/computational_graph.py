import numpy as np

#计算图
class Variable:
    def __init__(self, operation:type|None=None):
        self.operation = operation
    
    def destruct(self):
        self.operation = None

class Graph:
    def __init__(self):
        self.nodes = []
        self.parents = {}
        self.children = {}
        self.value = {}

    def add_node(self, node):
        self.nodes.append(node)
        self.parents[node] = []
        self.children[node] = []
        self.value[node]=np.array([], dtype=np.float32)

    def connect(self, parent, child):
        self.parents[child].append(parent)
        self.children[parent].append(child)

    def disconnect(self,variable,object,relation:str):
        if relation=="parents":
            self.parents[variable].remove(object)
        elif relation=="children":
            self.children[variable].remove(object)
        else:
            raise ValueError("relation must be one of (\"parents\",\"children\")")

    def change_value(self,variable,new_value):
        if not isinstance(new_value, np.ndarray) or new_value.dtype != np.float32:
            raise ValueError("new value must be a ndarray and dtype must be np.float32")
        self.value[variable]=new_value

    #更新全图中间节点数值
    def graph_evaluate(self):  
        for node in self.nodes:
            #跨文件测试
            #print("before")
            #breakpoint()
            #print("after")
            if node.operation is not None:
                #print(node.operation)
                evaluate(node,self)

    def destruct(self):
        self.nodes = []
        self.parents = {}
        self.children = {}
        self.value = {}

def get_operation(variable:Variable):
    return variable.operation

def get_inputs(variable:Variable,graph:Graph):
    if variable not in graph.nodes:
        raise ValueError("节点不在图中")
    return graph.parents[variable]

def get_consumers(variable:Variable,graph:Graph):
    if variable not in graph.nodes:
        raise ValueError("节点不在图中")
    return graph.children[variable]

def copy_variable_into_graph(graph0:Graph,variable:Variable,graph1:Graph):
    if not graph0.nodes:
        raise ValueError("原图没有节点")

    if variable in graph1.nodes:
        return

    if variable in graph0.nodes:
            graph1.add_node(variable)
            graph1.parents[variable]=graph0.parents[variable].copy()
            graph1.children[variable]=graph0.children[variable].copy()
            graph1.value[variable] = graph0.value[variable].copy()
    else:
        raise ValueError("节点不在原图中")

#查看子图
def create_subgraph_view(graph:Graph,variable_set:list,subgraph:Graph|None=None,order:str="parents",visited=None):
    if not graph.nodes:
        raise ValueError("图内没有节点")
    
    if visited is None:
        visited = set()
    
    if subgraph is None:
        subgraph=Graph()

    if order not in ("parents", "children"):
       raise ValueError("order 必须是 parents 或 children")

    for v in variable_set:
        if v in visited:
            continue
        visited.add(v)

        copy_variable_into_graph(graph,v,subgraph)
        if (order=="parents") and (graph.parents[v]):
            create_subgraph_view(graph,graph.parents[v],subgraph,order="parents",visited=visited)
            #考虑要不要.nodes倒序
            
        elif (order=="children") and (graph.children[v]):
            create_subgraph_view(graph,graph.children[v],subgraph,order="children",visited=visited)
    return subgraph

#创建z到variable_set的子图
def prune_graph(graph:Graph,variable_set:list,z:Variable):
    pruned_Graph=Graph()
    #查找z的所有parents
    parents_view=create_subgraph_view(graph,[z],order="parents")
    #查找variable_set的所有children
    children_view=create_subgraph_view(graph,variable_set,order="children")
    #如果同时在以上两个子图中，放入pruned_Graph
    for v in parents_view.nodes:
        if v in children_view.nodes:
            copy_variable_into_graph(parents_view,v,pruned_Graph)
    #暂时保留所有节点关系（debug发现不能保留，读取时会超范围，真的吗）
    #现改为parents全保留，但children修剪掉，通了
    node_set = set(pruned_Graph.nodes)
    for v in pruned_Graph.nodes:
        """
        for p in pruned_Graph.parents[v].copy():
            pruned_Graph.parents[v] = [
                p for p in pruned_Graph.parents[v] if p in node_set
            ]
        """
        for c in pruned_Graph.children[v].copy():
            pruned_Graph.children[v] = [
                    c for c in pruned_Graph.children[v] if c in node_set
            ]
        
    return pruned_Graph

#创建新节点进图
def create_new_node(graph:Graph|None,operation=None,parents:list=[]):
    if graph is None:
        raise ValueError("图不存在")
    new_variable=Variable(operation=operation)
    graph.add_node(new_variable)
    for parent in parents:
        graph.connect(parent,new_variable)
    return new_variable

#如果图里无值，从全局图取值
def get_value(graph,input):
    if input in graph.nodes:
        return graph.value[input].copy()
    elif input in global_graph.nodes:
        return global_graph.value[input].copy()
    else:
        raise ValueError(f"节点不在全局图里,{input.operation}")

#基本运算
"""
  op.fprop 建立前向节点
  op.bprop 建立新求导节点
  op.cal 返回当前节点数值

  所有局部导数都是雅可比矩阵的转置，
  逐元素操作是逐元素取导数之后和D逐元素相乘，
  是因为逐元素操作的雅可比矩阵转置是一个对角矩阵。
"""
class matrix_multiply:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"matrix_multiply异常") from e
        
        try:
            value=local_inputs[0]@local_inputs[1]
        except ValueError as e:
            raise ValueError(f"矩阵乘法形状不匹配: 输入1{local_inputs[0].shape}，输入2{local_inputs[1].shape}") from e
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,matrix_multiply,parents)
        return outcome

    @staticmethod
    def bprop(a,b,v,D): 
        if v is a:
            parents=[b]
            local_derivative=create_new_node(global_graph,transpose,parents)
            grad=create_new_node(global_graph,matrix_multiply,[D,local_derivative])
        elif v is b:
            parents=[a]
            local_derivative=create_new_node(global_graph,transpose,parents)
            grad=create_new_node(global_graph,matrix_multiply,[local_derivative,D])

        else:
            raise ValueError("待求变量不在输入中")
        return grad

class vector_dot:  

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"vector_dot异常") from e

        try:
            value=np.dot(local_inputs[0].reshape(-1),local_inputs[1].reshape(-1))
        except ValueError as e:
            raise ValueError(f"向量维数不一致") from e
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,vector_dot,parents)
        return outcome

    @staticmethod
    def bprop(a,b,v,D): 
        if v is a:
            parents=[b]
            local_derivative=create_new_node(global_graph,transpose,parents)
            D_broadc=create_new_node(global_graph,broadcast,[D,local_derivative])
            grad=create_new_node(global_graph,multiply_elementwise,[D_broadc,local_derivative])
        elif v is b:
            parents=[a]
            local_derivative=create_new_node(global_graph,transpose,parents)
            D_broadc=create_new_node(global_graph,broadcast,[D,local_derivative])
            grad=create_new_node(global_graph,multiply_elementwise,[local_derivative,D_broadc])

        else:
            raise ValueError("待求变量不在输入中")
        return grad

class variable_copy:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"variable_copy异常") from e

        value=local_inputs[0]
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,variable_copy,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            grad = create_new_node(
                global_graph,
                variable_copy,
                [D,a]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class transpose:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"transpose异常") from e

        value=local_inputs[0].T
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,transpose,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            grad = create_new_node(
                global_graph,
                transpose,
                [D,a] 
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class rectifier:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"rectifier异常") from e
            

        value=np.maximum(0,local_inputs[0])
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,rectifier,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            local_derivative = create_new_node(
                global_graph,
                is_positive,
                [a]
            )
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative, D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class is_positive:

    @staticmethod
    def cal(graph,inputs):

        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"is_positive异常") from e

        value=(local_inputs[0]>0).astype(float)
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,is_positive,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            grad=create_new_node(global_graph,set_Ns(0),[D,a])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

#需要广播自己写，不自动
def check_shape(a,b):
    if a.shape != b.shape:
        raise ValueError(f"运算要求输入形状相同: 输入a：{a.shape},输入b：{b.shape}")

class multiply_elementwise:
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"multiply_elementwise异常") from e

        try:
             check_shape(local_inputs[0],local_inputs[1])
        except ValueError as e:
            raise ValueError(f"逐元素乘法要求输入形状相同") from e
        value=local_inputs[0]*local_inputs[1]
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,multiply_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a,b,v,D):
        if v is a:
            parents=[b]
            local_derivative=create_new_node(global_graph,variable_copy,parents)
            grad=create_new_node(global_graph,multiply_elementwise,[local_derivative,D])

        elif v is b:
            parents=[a]
            local_derivative=create_new_node(global_graph,variable_copy,parents)
            grad=create_new_node(global_graph,multiply_elementwise,[local_derivative,D])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class add:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"add异常") from e        
        
        try:
            check_shape(local_inputs[0],local_inputs[1])
        except ValueError as e:
            raise ValueError(f"加法要求输入形状相同") from e
        value=local_inputs[0]+local_inputs[1]
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,add,parents)
        return outcome

    @staticmethod
    def bprop(a,b,v,D):
        if v is a:
            grad=create_new_node(global_graph,variable_copy,[D,a])
        elif v is b:
            grad=create_new_node(global_graph,variable_copy,[D,b])
        else:
            raise ValueError("待求变量不在输入中")
        return grad
    
class subtract:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"subtract异常") from e
            
        try:
            check_shape(local_inputs[0],local_inputs[1])
        except ValueError as e:
            raise ValueError(f"减法要求输入形状相同") from e
        value=local_inputs[0]-local_inputs[1]
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,subtract,parents)
        return outcome

    @staticmethod
    def bprop(a,b,v,D):
        if v is a:
            grad=create_new_node(global_graph,variable_copy,[D,a])
        elif v is b:
            grad=create_new_node(global_graph,negative_copy,[D,b])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class negative_copy:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"negative_copy异常") from e

        value=-1*local_inputs[0]
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,negative_copy,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            grad = create_new_node(
                global_graph,
                negative_copy,
                [D,a]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class broadcast:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                raise  ValueError(f"broadcast异常") from e

        value=np.broadcast_to(local_inputs[0],local_inputs[1].shape)
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,broadcast,parents)
        return outcome

    @staticmethod
    def bprop(a, b, v, D):
        if v is a:
            a_value=get_value(global_graph,a)
            b_value=get_value(global_graph,b)

            a_shape = a_value.shape
            b_shape = b_value.shape

            ndim = max(len(a_shape), len(b_shape))

            a_shape = (1,) * (ndim - len(a_shape)) + a_shape
            b_shape = (1,) * (ndim - len(b_shape)) + b_shape

            axis = np.where((np.array(a_shape) == 1) & (np.array(b_shape)>1))[0]
            grad=D
            for ax in axis:
                grad = create_new_node(
                    global_graph,
                    sum_axis(ax),
                    [grad,a]
                )
        
        elif v is b:
            grad=create_new_node(global_graph,set_Ns(0),[b])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class sqr_elementwise:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"sqr_elementwise异常") from e

        value=np.square(local_inputs[0])
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,sqr_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            parents=[a]
            local_derivative=create_new_node(global_graph,dsqr_elementwise,parents)
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative,D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class dsqr_elementwise:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"dsqr_elementwise异常") from e

        value=2*local_inputs[0]
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,dsqr_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            parents=[a]
            local_derivative=create_new_node(global_graph,set_Ns(2),parents)
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative,D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class set_Ns:

    def __init__(self,num):
        self.num=num

    
    def cal(self,graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"set_Ns异常") from e

        value=np.full_like(local_inputs[0],self.num,dtype=float)
        return value

    
    def fprop(self,a):
        parents=[a]
        outcome=create_new_node(global_graph,set_Ns(self.num),parents)
        return outcome
    
    
    def bprop(self,a,v,D):
        if v is a:
            grad = create_new_node(
                global_graph,
                set_Ns(0),
                [D,a]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class sum_axis:

    def __init__(self,num):
        self.axis=num
    
    def cal(self,graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                raise  ValueError(f"sum异常") from e

        value=np.sum(local_inputs[0],axis=self.axis,keepdims=True)
        return value

    def fprop(self,a):
        parents=[a]
        outcome=create_new_node(global_graph,sum_axis(self.axis),parents)
        return outcome

    def bprop(self, a, v, D):
        if v is a:
            parents=[D,a]
            grad = create_new_node(
                global_graph,
                broadcast,
                parents
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class exponential_elementwise:
    
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"exponential_elementwise异常") from e

        #求e^x-1不能直接用这个+1
        value=np.exp(local_inputs[0])
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,exponential_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            local_derivative=create_new_node(global_graph,exponential_elementwise,[a])
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative,D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class log_elementwise:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"log_elementwise异常") from e

        if np.any(local_inputs[0] <= 0):
            raise ValueError("存在输入小于等于0，对log非法")
        value=np.log(local_inputs[0])
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,log_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            local_derivative=create_new_node(global_graph,reciprocal_elementwise,[a])
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative,D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class reciprocal_elementwise:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"reciprocal_elementwise异常") from e

        #0除这个写法np自己会报错
        try:
            value=1 / (local_inputs[0])
        except ZeroDivisionError:
            raise ValueError("输入为0，无法计算倒数")
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,reciprocal_elementwise,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            local_derivative_0=create_new_node(global_graph,sqr_elementwise,[a])
            local_derivative_1=create_new_node(global_graph,reciprocal_elementwise,[local_derivative_0])
            local_derivative=create_new_node(global_graph,negative_copy,[local_derivative_1])
            grad = create_new_node(
                global_graph,
                multiply_elementwise,
                [local_derivative,D]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class mean:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"mean异常") from e

        n=local_inputs[0].shape[-1]
        if n == 0:
            raise ValueError("输入变量没有元素")
        #沿最后一维
        sum=np.sum(local_inputs[0], axis=-1, keepdims=True)
        value=sum / n
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,mean,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            a_value=get_value(global_graph,a)
            n=a_value.shape[-1]
            if n == 0:
                raise ValueError("输入变量没有元素")
            n_variable=create_new_node(global_graph,None,[])
            global_graph.change_value(n_variable,np.array(np.float32(1/n)))
            n_variable_broad=create_new_node(global_graph,broadcast,[n_variable,D])
            D_prebc=create_new_node(global_graph,multiply_elementwise,[D,n_variable_broad])
            grad = create_new_node(
                global_graph,
                broadcast,
                [D_prebc,a]
            )
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class flatten_to_row:
    
    @staticmethod
    
    #一次展平一个维度为行向量
    def cal(graph,inputs):
        
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"flatten_to_row异常") from e

        value = local_inputs[0].reshape(*local_inputs[0].shape[:-2],-1)
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,flatten_to_row,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):

        if v is a:
            grad=create_new_node(global_graph,reshape,[D,a])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class reshape:
    #将最后一维reshape
    @staticmethod
    def cal(graph,inputs):
        
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"reshape异常") from e
        
        shape=local_inputs[1].shape
        value=np.reshape(local_inputs[0],shape=shape)
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,reshape,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        
        if v is a:
            grad=create_new_node(global_graph,flatten_to_row,[D,a])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

"""
class minus_max:
    
    @staticmethod
    def cal(graph,inputs):
        
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                raise  ValueError(f"minus_max异常") from e

        value = local_inputs[0] - np.max(local_inputs[0],axis=-1,keepdims=True)
        return value

    @staticmethod
    def fprop(a,b):
        parents=[a,b]
        outcome=create_new_node(global_graph,minus_max,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            a_value=get_value(global_graph,a)
            max_index = np.argmax(a_value, axis=-1)
            grad=create_new_node(global_graph,reshape,[D,a])
        else:
            raise ValueError("待求变量不在输入中")
        return grad
"""
    
#标量乘法

#复合函数

#定义logistic_sigmoid and softmax
class softmax:
    #默认处理行向量
    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"softmax异常") from e

        shifted = local_inputs[0] - np.max(local_inputs[0],axis=-1,keepdims=True)
        exp=np.exp(shifted)
        normal=np.sum(exp,axis=-1,keepdims=True)
        value=exp/normal
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,softmax,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            softmax_a=create_new_node(global_graph,softmax,[a])
            pre_dot=create_new_node(global_graph,multiply_elementwise,[softmax_a,D])
            dot=create_new_node(global_graph,sum_axis(-1),[pre_dot])
            dot_broad=create_new_node(global_graph,broadcast,[dot,D])
            D_modi=create_new_node(global_graph,subtract,[D,dot_broad])
            grad=create_new_node(global_graph,multiply_elementwise,[softmax_a,D_modi])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

class sigmoid:

    @staticmethod
    def cal(graph,inputs):
        local_inputs=[]
        for input in inputs:
            try:
                local_inputs.append(get_value(graph,input))
            except ValueError as e:
                        raise  ValueError(f"sigmoid异常") from e

        a=local_inputs[0]
        value = np.empty_like(a, dtype=np.float32)
        mask=(a >= 0)
        value[mask] = 1.0 / (np.exp(-a[mask]) + 1.0)
        value[~mask] = np.exp(a[~mask]) / (np.exp(a[~mask]) + 1.0)
        return value

    @staticmethod
    def fprop(a):
        parents=[a]
        outcome=create_new_node(global_graph,sigmoid,parents)
        return outcome

    @staticmethod
    def bprop(a, v, D):
        if v is a:
            sigmoid_a=create_new_node(global_graph,sigmoid,[a])
            nega_a=create_new_node(global_graph,negative_copy,[a])
            comp_sigmoid_a=create_new_node(global_graph,sigmoid,[nega_a])
            local_derivative=create_new_node(global_graph,multiply_elementwise,[sigmoid_a,comp_sigmoid_a])
            #print(type(local_derivative), repr(local_derivative))
            #print(type(D), D)
            grad=create_new_node(global_graph,multiply_elementwise,[local_derivative,D])
        else:
            raise ValueError("待求变量不在输入中")
        return grad

global_graph=None #使用时初始化

#calculate节点数值
def evaluate(variable:Variable,graph:Graph):
    op=variable.operation
    inputs=get_inputs(variable,graph)
    graph.value[variable]=op.cal(graph,inputs)
