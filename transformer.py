import tensorflow as tf
import numpy as np
# from tensorflow.keras import layers

"生成词的位置嵌入"
def get_angles(pos, i, d_model):
    angle_rates = 1 / np.pow(10000, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates

def positional_encoding(position, d_model):
    "position-多少个词"
    "d_model-多少维特征"
    # np.arange()-生成等差序列数组
    # np.arange(position) -> 生成等差序列(10,), 假设postion=10
    # np.arange(position)[:, np.newaxis] -> 扩展维度, (10,1)
    # 同理对于d_model一样, 生成(1,512)
    angle_rads = get_angles(np.arange(position)[:, np.newaxis], 
                            np.arange(d_model)[np.newaxis,:], d_model)
    # angle_rads广播后, 变成(position, d_model)
    # 第2i项采用sin
    # [:, 0::2] -> 所有行,从0列开始, 步长2取列(偶数列), 对于d_model这一个维度进行sin,cos运算
    sines = np.sin(angle_rads[:, 0::2]) # (10, 256)
    # 第2i+1项采用cos
    # [:, 1::2] -> 所有行, 从1列开始, 步长2取列(奇数列)
    cones = np.cos(angle_rads[:, 1::2]) # (10, 256)

    pos_encoding = np.concatenate([sines, cones], axis=-1) # 拼接恢复维度->(10,512)
    # ...表示剩余维度保留
    pos_encoding = pos_encoding[np.newaxis, ...] # 新增一个维度 -> (1,10,512)
    return tf.cast(pos_encoding, dtype=tf.float32) # tf.cast-将张量转换数据类型

"实现缩放点积注意力"
def scaled_dot_attention(q, k, v, mask):
    "q,k,v - [bs,num_heads, seq_len_q/seq_len_k/seq_len_v, depth_q/depth_k/depth_v]"
    # 其中seq_k = seq_v, 而和q可以不同, 也可以相同
    matmul_qk = tf.matmul(q, k, transpose_b=True) # [bs, num_heads,seq_len_q, seq_len_k]
    dk = tf.cast(tf.shape(k)[-1], tf.float32)
    scaled_attention_logits = matmul_qk / tf.math.sqrt(dk) # [bs, num_heads, seq_len_q, seq_len_k]
    # 掩码(可选)
    if mask is not None:
        scaled_attention_logits += (mask * 1e-9)
    attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1) 
    # seq_len_k = seq_len_v
    # attention_weights - [bs, num_heads,seq_len_q, seq_len_k]
    # [bs, num_heads, seq_len_q, seq_len_k] * [bs,num_heads,seq_len_v,depth_v]
    output = tf.matmul(attention_weights, v) # [bs, num_heads, seq_len_q, depth_v]
    return output, attention_weights

"实现多头注意力"
class MultiHeadAttention(tf.keras.layers.Layer):
    def __init__(self, d_model, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0
        # 定义分头后的维度
        self.depth = d_model // num_heads
        # 定义q,k,v矩阵
        self.wq = tf.keras.layers.Dense(d_model)
        self.wk = tf.keras.layers.Dense(d_model)
        self.wv = tf.keras.layers.Dense(d_model) 
        self.dense = tf.keras.layers.Dense(d_model)

    def split_heads(self,x, batch_size):
        # 分头, 将头个数的维度放到seq_len前面
        # reshape(x, shape)-只能使用一个-1, 自动计算该维度的值
        # x-[bs,seq_len,d_model] -> [bs, seq_len, num_heads, depth],-1用来自动计算第二个维度的值
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0,2,1,3]) # [bs,num_heads,seq_len,depth]
    
    def call(self, v, k, q, mask):
        batch_size = tf.shape(q)[0]
        q = self.wq(q)
        k = self.wk(k)
        v = self.wv(v)
        # 分头
        q = self.split_heads(q, batch_size) # [bs,num_heads,seq_len,depth]
        k = self.split_heads(k ,batch_size)
        v= self.split_heads(v, batch_size)
        # 缩放点积注意力
        scaled_attention, attention_weights = scaled_dot_attention(q,k,v,mask) 
        # output-[bs, num_heads, seq_len_q, depth_v]
        scaled_attention = tf.transpose(scaled_attention, [0,2,1,3]) # [bs,seq_len_q,num_heads,depth_v]
        # 合并多头
        # seq_len_q * num_heads * depth_v / self.d_model, 其中d_model = num_heads * depth_v, 只剩下seq_len_q(-1)
        # concact_attention - [bs, seq_len_q, d_model]
        concact_attention = tf.reshape(scaled_attention, (batch_size, -1, self.d_model))
        # 全连接层输出
        output = self.dense(concact_attention)

        return output, attention_weights





