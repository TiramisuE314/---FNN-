import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent))

from src import computational_graph as cg

#交叉熵根据模型自己写
def cross_entropy_sigmoid(p_pred:cg.Variable, z_pred:cg.Variable, y_true:cg.Variable):
    nega_two=cg.set_Ns(-2).fprop(y_true)
    one=cg.set_Ns(1).fprop(y_true)
    product0=cg.multiply_elementwise.fprop(nega_two, y_true)
    plus0=cg.add.fprop(product0, one)
    product1=cg.multiply_elementwise.fprop(plus0, z_pred)
    exp=cg.exponential_elementwise.fprop(product1)
    plus1=cg.add.fprop(exp, one)
    log=cg.log_elementwise.fprop(plus1)
    #mean默认处理行向量，列向量需转置
    log_T=cg.transpose.fprop(log)
    weighted=cg.mean.fprop(log_T)
    return weighted

def cross_entropy_softmax(p_pred:cg.Variable, z_pred:cg.Variable, y_true:cg.Variable):

    z_i_pre=cg.multiply_elementwise.fprop(z_pred,y_true)
    z_i=cg.sum_axis(-1).fprop(z_i_pre)
    exp_z=cg.exponential_elementwise.fprop(z_pred)
    sum_exp_z=cg.sum_axis(-1).fprop(exp_z)
    log_sum=cg.log_elementwise.fprop(sum_exp_z)
    diff=cg.subtract.fprop(log_sum,z_i)
    diff_T=cg.transpose.fprop(diff)
    weighted=cg.mean.fprop(diff_T)
    return weighted

def affine_mapping(h:cg.Variable,params:cg.Variable,bias_term:cg.Variable):
    pre_act=cg.matrix_multiply.fprop(h,params)
    bias=cg.broadcast.fprop(bias_term,pre_act)
    pre_act_bias=cg.add.fprop(pre_act,bias)
    return pre_act_bias

def ReLU(h:cg.Variable,params:cg.Variable,bias_term:cg.Variable):
    # h can be a matrix
    pre_act=affine_mapping(h,params,bias_term)
    relu=cg.rectifier.fprop(pre_act)
    return relu,pre_act

def Sigmoid(h:cg.Variable,params:cg.Variable,bias_term:cg.Variable):
    #h is a vector
    z=affine_mapping(h,params,bias_term)
    sigmoid=cg.sigmoid.fprop(z)
    return sigmoid,z

def Softmax(h:cg.Variable,params:cg.Variable,bias_term:cg.Variable):
    #h is a matrix
    z=affine_mapping(h,params,bias_term)
    softmax=cg.softmax.fprop(z)
    return softmax,z

def create_input_variable(x_matrix:cg.np.ndarray,y_vector:cg.np.ndarray,graph:cg.Graph)->tuple[cg.Variable,cg.Variable]:
    X_matrix=cg.create_new_node(graph,operation=None,parents=[])
    graph.change_value(X_matrix,x_matrix)
    Y_vector=cg.create_new_node(graph,operation=None,parents=[])
    graph.change_value(Y_vector,y_vector)
    return X_matrix, Y_vector

def create_full_connections(graph:cg.Graph,input_dim:int,output_dim:int)->tuple[cg.Variable,cg.Variable]:
    W_matrix=cg.create_new_node(graph,operation=None,parents=[])
    #He Gaussian initialization for weights
    graph.value[W_matrix]=(cg.np.random.randn(input_dim,output_dim)*cg.np.sqrt(2/input_dim)).astype(cg.np.float32)
    b_vector=cg.create_new_node(graph,operation=None,parents=[])
    graph.value[b_vector]=(cg.np.ones((1,output_dim))*0.1).astype(cg.np.float32)
    return W_matrix,b_vector

func_dict={
    "sigmoid":Sigmoid,
    "ReLU":ReLU,
    "Affine_mapping":affine_mapping,
    "softmax":Softmax,
}

cost_func_dict={
    "cross_entropy_sigmoid":cross_entropy_sigmoid,
    "cross_entropy_softmax":cross_entropy_softmax,
}


def feedforward_neuro_network(depth:int,
                              width:list[int],
                              inputs:tuple[cg.np.ndarray, cg.np.ndarray],
                              output:str="sigmoid",
                              hidden_activation:list[str]|None = None,
                              cost_func:str|None = None):

    #创建全局图
    cg.global_graph=cg.Graph()

    if not isinstance(inputs[0], cg.np.ndarray) or not isinstance(inputs[1], cg.np.ndarray):
        raise TypeError("x_matrix and y_vector must be numpy ndarrays.")

    if inputs[0].ndim != 2:
        raise ValueError("x_matrix must be a 2D numpy ndarray.")

    X_matrix, Y_vector=create_input_variable(inputs[0], inputs[1], cg.global_graph)

    if not isinstance(depth, int) or depth<=0:
        raise ValueError("depth must be a positive integer.")
    if depth!=len(width):
        raise ValueError("depth must be equal to the length of width list.")
    params_list=[]
    bias_list=[]
    for i in range(depth):
        if not isinstance(width[i], int) or width[i]<=0:
            raise ValueError("width must be positive integers.")
        if i==0:
            W_matrix, b_vector=create_full_connections(cg.global_graph,inputs[0].shape[1],width[i])
        else:
            W_matrix, b_vector=create_full_connections(cg.global_graph,width[i-1],width[i])
        params_list.append(W_matrix)
        bias_list.append(b_vector)

    if not isinstance(output, str):
        raise TypeError("output must be a string.")
    if output not in func_dict:
        raise ValueError("output must be one of the following: {}".format(list(func_dict.keys())))
    if hidden_activation is None:
        hidden_activation = ["ReLU"] * (depth - 1)
    if not isinstance(hidden_activation, list) or not all(isinstance(act, str) for act in hidden_activation):
        raise TypeError("hidden_activation must be a list of strings.")
    if not all(activation in func_dict for activation in hidden_activation):
        raise ValueError("hidden_activation must be a list of valid activation function names.")
    if len(hidden_activation) != depth-1:
        raise ValueError("hidden_activation must have length equal to depth-1.")
    #创建前向图
    func_list=[hidden_activation[i] for i in range(depth-1)]+[output]
    h_list=[]
    pre_act_list=[]
    for i in range(depth):
        if i==0:
            h, pre_act=func_dict[func_list[i]](X_matrix,params_list[i],bias_list[i])
        else:
            h, pre_act=func_dict[func_list[i]](h_list[i-1],params_list[i],bias_list[i])
        h_list.append(h)
        pre_act_list.append(pre_act)
    y_pred=h_list[-1]
    z_pred=pre_act_list[-1]

    if cost_func is None:
        cost_func="cross_entropy_"+output
    if cost_func not in cost_func_dict:
        raise ValueError("cost_func must be one of the following: {}".format(list(cost_func_dict.keys())))
    cost=cost_func_dict[cost_func](h_list[-1],pre_act_list[-1],Y_vector)
    return cg.global_graph,(y_pred,z_pred), (X_matrix, Y_vector),params_list, bias_list,cost

def backward_propagation(global_graph:cg.Graph,z:cg.Variable,v_set:list[cg.Variable]):
    grad_table: dict[cg.Variable, cg.Variable]={}
    pruned_graph=cg.prune_graph(global_graph,v_set,z)
    
    #Variable参与运算
    one=cg.create_new_node(global_graph)
    global_graph.value[one]=cg.np.ones_like(global_graph.value[z], dtype=cg.np.float32)
    grad_table[z]=one

    for v in v_set:
        build_grad_table(grad_table,v,global_graph,pruned_graph)
    
    return grad_table

def build_grad_table(grad_table,v,global_graph,pruned_graph):
    if v in grad_table and grad_table[v] is not None:
        return grad_table[v]
    children=cg.get_consumers(v,pruned_graph)
    #排查是不是子图的问题
    #是子图边界的问题
    #children=cg.get_consumers(v,global_graph)
    grad=[]
   
    for c in children:
        D=build_grad_table(grad_table,c,global_graph,pruned_graph)
        op=cg.get_operation(c)
        inputs=cg.get_inputs(c,pruned_graph)
        #inputs=cg.get_inputs(c,global_graph)
        #print(repr(op))
        grad0=op.bprop(*inputs,v,D)
        grad.append(grad0)
    
    #节点累加
    #print(len(grad))
    total_grad=grad[0]
    
    for g in grad[1:]:
        total_grad=cg.create_new_node(global_graph,cg.add,[total_grad,g])
    
    grad_table[v]=total_grad
    return total_grad

#回滚
def roll_back(graph,v_set,old_values):
    for value in old_values.values():
        if not isinstance(value, cg.np.ndarray) or value.dtype != cg.np.float32:
            raise ValueError("value must be a ndarray and dtype must be np.float32")
    for v in v_set:
        if v not in old_values.keys():
            raise ValueError("variable not in old_values")
    for v in v_set:
        graph.change_value(v,old_values[v])

def gradient_descend(graph, grad_table, params_list, lr=cg.np.float32(0.01)):
    
    #取值和梯度
    #写回滚
    if not grad_table:
        raise ValueError("梯度表为空")

    old_values={}
    grad_values={}
    for v in params_list:
        old_values[v]=cg.get_value(graph,v)
        grad_values[v]=cg.get_value(graph,grad_table[v])
    
    for v in params_list:
    #修改值
        new_value=(old_values[v]-grad_values[v]*lr).astype(cg.np.float32)
        try:
            graph.change_value(v,new_value)
        except Exception as e:
            print(f"更新参数数值失败：{e}")
            roll_back(graph,params_list,old_values)
            raise

#载入参数
def load_parametres(graph,params_list,param_values:list[cg.np.ndarray]):
    #检查值是否和参数形状相同，长度是否一致
    if len(params_list)!=len(param_values):
        raise ValueError("参数数量不匹配")
        
    i=0
    for v in params_list:
        if graph.value[v].shape == param_values[i].shape:
            i+=1
        else:
            raise ValueError("参数形状不匹配")
    i=0
    for v in params_list:
        graph.change_value(v,param_values[i])
        i+=1

def Trainer(global_graph, grad_table, cost, x_matrix, y_vector, X_matrix:cg.Variable, Y_vector:cg.Variable, params_list, lr, n=5000, cost_threshould=cg.np.float32(0.001), mini_batch_size=None):

    if not grad_table:
        raise ValueError("The grad_table is empty, please run backward_propagation() first.")
    
    #stochastic GD
    if mini_batch_size is None:
        mini_batch_size=int(0.25*x_matrix.shape[0])
    
    if mini_batch_size <36:#可以使用高斯分布假设检验的最小样本数，随便找的没依据
        raise ValueError("Too small dataset")

    cost_values=[]
    param_values=[]
    small_enough=0
    for i in range(n):
        #计算代价函
        old_cost_value=cg.get_value(global_graph,cost)
        if old_cost_value is None:
            global_graph.graph_evaluate()
            old_cost_value=cg.get_value(global_graph,cost)

        #抽取样本
        x_batch,y_batch,indices= choice(x_matrix,y_vector,mini_batch_size)

        global_graph.change_value(X_matrix,x_batch)
        global_graph.change_value(Y_vector,y_batch)
        global_graph.graph_evaluate()
        cost_value=cg.get_value(global_graph,cost)
        cost_values.append(cost_value.reshape(()))
        #判断当前代价变化是否够小,如果够小，退出循环 
        if (abs(old_cost_value-cost_value)<=cost_threshould) and i!=0:
            if small_enough>=2:
                print(i)
                break
            else:
                small_enough+=1

        else:
            small_enough=0
        #对参数进行梯度下降
        gradient_descend(global_graph, grad_table, params_list, lr)
    
    for v in params_list:
        param_values.append(cg.get_value(global_graph,v))

    return param_values,cost_value,cost_values

def choice(x_matrix,y_vector,mini_batch_size:int):

        indices = cg.np.random.choice(
            x_matrix.shape[0],
            size=mini_batch_size,
            replace=False
        )
        x_batch = x_matrix[indices]
        y_batch = y_vector[indices]

        return x_batch,y_batch,indices