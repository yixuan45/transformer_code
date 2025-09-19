# -*- coding: utf-8 -*-
# import
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
# from
from tqdm import tqdm


class PoswiseFeedForwardNet(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        # 第一个线性层：从d_model映射到d_ff（通常d_ff是d_model的4倍）
        self.fc1 = nn.Linear(d_model, d_ff)
        # 第二个线性层：从d_ff映射回d_model
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x形状: [batch_size, seq_len, d_model]
        x = self.fc1(x)  # [batch_size, seq_len, d_ff]
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)  # [batch_size, seq_len, d_model]
        return x


## 2.Encoder 部分包含三个部分：词向量embedding，位置编码部分，注意力层及后续的前馈神经网络
class Encoder(nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.src_emb = nn.Embedding(src_vocab_size, d_model)  ## 这个其实就是去定义生成一个矩阵，大小是src_vocab_size*d_model
        self.pos_emb = PositionalEncoding(d_model)  ## 位置编码情况，这里是固定的正余弦函数，也可以使用类似词向量的nn.Embedding获得一个可以更新学习的位置编码
        self.layers = nn.ModuleList([EncoderLayer() for _ in range(n_layers)])

    def forward(self, enc_inputs):
        ## 这里我们的enc_inputs的形状是：[batch_size x source_len]

        ## 下面这个代码通过src_emb，进行索引定位，enc_outputs输出形状是[batch_size,src_len,d_model]
        enc_outputs = self.src_emb(enc_inputs)

        ## 这里是位置编码，把两者相加放入到了这个函数里面，从这里可以去看一下位置编码函数的视线
        # 1.将第 0 维和第 1 维互换，结果形状变为 [batch_size, seq_len, d_model]，适配位置编码层的输入格式
        # 2.将维度换回 [seq_len, batch_size, d_model]，恢复成编码器输出原本的格式。
        enc_outputs = self.pos_emb(enc_outputs.transpose(0, 1)).transpose(0, 1)

        ## get_attn_pad_mask是为了得到句子中pad的位置信息，给到模型后面，在计算自注意力和交互注意力的时候去掉pad符号的影响，去看一下这个函数
        enc_self_attn_mask = get_attn_pad_mask(enc_inputs, enc_inputs)
        enc_self_attns = []
        for layer in self.layers:
            ## 去看看EncoderLayer层函数5.
            enc_outputs, enc_self_attn = layer(enc_outputs, enc_self_attn_mask)
            enc_self_attns.append(enc_self_attn)
        return enc_outputs, enc_self_attns


## 3.PositionalEncoding代码实现
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        ## 位置编码的实现其实很简单，直接对照公式去敲就可以，下面这个代码只是其中一种实现方式
        ## 从理解来讲，需要注意的就是偶数和奇数在公式上有一个共同部分，我们使用log函数把次方拿下来，方便计算；
        ## 假设我的d_model是512，那么公式里的pos代表的从0,1,2,3,..511的每一个位置，2i那个符号中i从0取到255，那么2i对应取值就是0,2,4...510
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # unsqueeze的作用是在增加一个维度
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  ## 这里需要注意的是pe[:,0::2]这个用法，就是从0开始到最后面，步长为2，其实代表的就是偶数位置
        pe[:, 1::2] = torch.cos(position * div_term)  ## 这里需要注意的是pe[:,1::2]这个用户，就是从1开始到最后面，步长为2，其实代表的就是奇数位置
        ## 上面代码获取之后得到的pe:[max_len*d_model]

        ## 下面这个代码之后，我们得到的pe形状是:[max_len*1*d_model]
        pe = pe.unsqueeze(0).transpose(0, 1)

        self.register_buffer('pe', pe)  # 定一个缓冲区，其实简单理解为这个参数不更新，register_buffer() 是
        # torch.nn.Module 类的一个方法，用于在模型中注册一个非参数张量（buffer）。这些张量不是模型的可学习参数（不会被优化器更新），但会被视为模型状态的一部分

    def forward(self, x):
        """
        x:[seq_len,batch_size,d_model]
        :param x:
        :return:
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


## 4.get_attn_pad_mask

## 比如说，我现在的句子长度是5，在后面注意力机制的部分，我们在计算出来QK转置除以根号之后，softmax之前，我们得到的形状
## len_input*len*input 代表每个单词对其余包含自己的单词的影响力

## 所以这里我需要有一个同等大小形状的矩阵，告诉我那个位置是PAD部分，之后在计算计算softmax之前会把这里置为无穷大；

## 一定需要注意的是这里得到的矩阵形状是batch_size x len_q x len_k，我们是对k中的pad符号进行标识，并没有对k中的做表示，因为没必要

## seq_q和seq_k不一定一致，在交互注意力，q来自解码端，k来自编码端，所以告诉模型编码这边pad符号信息就可以，解码端的pad信息在交互注意力层是没有用到的。

def get_attn_pad_mask(seq_q, seq_k):
    batch_size, len_q = seq_q.size()
    batch_size, len_k = seq_k.size()
    # eq(zero) is PAD token
    pad_attn_mask = seq_k.data.eq(0).unsqueeze(1)  # batch_size x 1 x len_k,one is masking
    return pad_attn_mask.append(batch_size, len_q, len_k)  # batch_size x len_q x len_k


## 5.EncoderLayer:包含两个部分，多头注意力机制和前馈神经网络
class EncoderLayer(nn.Module):
    def __init__(self):
        super(EncoderLayer, self).__init__()
        self.enc_self_attn = MultiHeadAttention()
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)

    def forward(self, enc_inputs, enc_self_attn_mask):
        ## 下面这个就是做自注意力层，输入是enc_inputs,形状是[batch_size x seq_len x d_model]需要注意的是最初是的QKV矩阵是等同于这个输入的，去看一下enc_self_attn函数
        enc_outputs, attn = self.enc_self_attn(enc_inputs, enc_inputs, enc_inputs,
                                               enc_self_attn_mask)  # enc_inputs to same Q,K,V
        enc_outputs = self.pos_ffn(enc_outputs)  # enc_outputs:[batch_size x len_q x d_model]
        return enc_outputs, attn


## 6.MultiHeadAttention
class MultiHeadAttention(nn.Module):
    def __init__(self):
        super(MultiHeadAttention, self).__init__()
        ## 输入进来的QKV是相等的，我们会使用映射linear做一个映射得到参数矩阵Wq，Wk，Wv
        self.W_Q = nn.Linear(d_model, d_k * n_heads)
        self.W_K = nn.Linear(d_model, d_k * n_heads)
        self.W_V = nn.Linear(d_model, d_v * n_heads)
        self.linear = nn.Linear(d_v * n_heads, d_model)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, Q, K, V, attn_mask):
        ## 这里多头分为这几个步骤，首先映射分头，然后计算atten_scores，然后计算atten_value;
        ## 输入进来的数据形状：Q：[batch_size x len_q x d_model],K:[batch_size x len_k x d_model],V:[batch_size x len_k x d_model]
        residual, batch_size = Q, Q.size()
        ## (B,S,D)->proj -> (B,S,D) -split ->(B,S,H,W) -trans->(B,H,S,W)

        ## 下面这个就是先映射，后分头;一定要注意的是q和k分头之后是一致的，所以一看这里都是dk
        q_s = self.W_Q(Q).view(batch_size, -1, n_heads, d_k).transpose(1, 2)  # q_s:[batch_size x n_heads x len_q x d_k]
        k_s = self.W_K(K).view(batch_size, -1, n_heads, d_k).transpose(1, 2)
        v_s = self.W_V(V).view(batch_size, -1, n_heads, d_v).transpose(1, 2)

        ## 输入进行的attn_mask形状是batch_size x len_q x len_k,然后经过下面这个代码得到 新的attn_mask:[batch_size x n_heads x len_q x len_k]，就是把pad信息重复了n个头
        attn_mask = attn_mask.unsqueeze(1).repeat(1, batch_size, 1, 1)

        ## 然后我们计算 ScaledDotProductAttention 这个函数，
        ## 得到的结果有两个:context :[batch_size x n_heads x len_q x d_v],attn:[batch_size x n_heads x len_q x len_k]
        context, attn = ScaledDotProductAttention()(q_s, k_s, v_s, attn_mask)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1,
                                                            n_heads * d_v)  # context :[batch_size x len_q x n_heads * d_v]
        output = self.linear(context)
        return self.layer_norm(output + residual), attn  # output:[batch_size x len_q x d_model]


## 7. ScaledDotProductAttention
class ScaledDotProductAttention(nn.Module):
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, Q, K, V, attn_mask):
        ## 输入进来的维度分别是[batch_size x n_heads x len_q x d_k] k:[batch_size x n_heads x len_k x d_k] V:[batch_size x n_heads x len_k x d_v]
        ## 首先经过matmul函数得到的scores形状是:[batch_size x n_heads x len_q x len_k]
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(d_k)
        attn = nn.Softmax(dim=-1)(scores)
        context = torch.matmul(attn, V)
        return context, attn


def get_attn_subsequent_mask(seq_q, seq_k):
    """
    生成解码器自注意力的“未来信息屏蔽矩阵”（Subsequent Mask）
    作用：确保解码时，当前位置只能关注到前面的位置，无法关注后面的“未来”位置

    参数:
        seq_q: 解码端Q的输入序列，形状为 [batch_size, len_q]（len_q = 解码输入长度）
        seq_k: 解码端K的输入序列，形状为 [batch_size, len_k]（自注意力中 len_q = len_k）

    返回:
        subsequent_mask: 未来信息屏蔽矩阵，形状为 [batch_size, len_q, len_k]
                         矩阵值为 True 表示该位置需被屏蔽，False 表示可正常关注
    """
    # 1. 获取批量大小和序列长度（自注意力中 len_q = len_k，取其一即可）
    batch_size, len_q = seq_q.size()
    len_k = seq_k.size(1)  # 确保与K的长度匹配（避免潜在维度不兼容）

    # 2. 生成基础的下三角掩码矩阵（shape: [len_q, len_k]）
    #    - torch.ones(len_q, len_k) 生成全1矩阵
    #    - .triu(diagonal=1) 取上三角部分（diagonal=1 表示不包含主对角线），上三角设为1，下三角设为0
    #    - 最终基础掩码：上三角为1（需屏蔽），下三角（含主对角线）为0（可关注）
    subsequent_mask = torch.ones(len_q, len_k, device=seq_q.device).triu(diagonal=1)

    # 3. 扩展维度以适配批量数据（shape: [1, len_q, len_k] → [batch_size, len_q, len_k]）
    #    - unsqueeze(0) 增加批量维度
    #    - repeat(batch_size, 1, 1) 对每个样本重复相同的掩码（每个样本的未来屏蔽规则一致）
    subsequent_mask = subsequent_mask.unsqueeze(0).repeat(batch_size, 1, 1)

    # 4. 转换为布尔类型（True表示需屏蔽，False表示正常）
    subsequent_mask = subsequent_mask.bool()

    return subsequent_mask


class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_emb = PositionalEncoding(d_model, dropout=0.1)
        self.layers = nn.ModuleList([DecoderLayer() for _ in range(n_layers)])

    def forward(self, dec_inputs, enc_inputs, enc_outputs):  # dec_inputs: [batch_size x target_len]
        dec_outputs = self.tgt_emb(dec_inputs)  # [batch_size,tgt_len,d_model]
        dec_outputs = self.pos_emb(dec_outputs.transpose(0, 1)).transpose(0, 1)  # [batch_size,tgt_len,d_model]

        ## get_attn_pad_mask 自注意力层的时候的pad部分
        dec_self_attn_pad_mask = get_attn_pad_mask(dec_inputs, dec_inputs)

        ## get_attn_subsequent_mask 这个做的是自注意层的mask部分，就是当前单词之后看不到，使用一个上三角为1的矩阵
        dec_self_attn_subsequent_mask = get_attn_subsequent_mask(dec_inputs, dec_inputs)

        ## 两个矩阵相加，大于0的为1，不大于0的为0，为1的在之后就会被fill到无限小
        dec_self_attn_mask = torch.gt((dec_self_attn_pad_mask + dec_self_attn_subsequent_mask).float(), 0)

        ## 这个做的是交互注意力机制中的mask矩阵，enc的输入是k，我去看这个k里面哪些是pad符号，给到后面的模型;注意哦，我q肯定也是有pad符号
        dec_enc_attn_mask = get_attn_pad_mask(dec_inputs, enc_inputs)

        dec_self_attns, dec_enc_attns = [], []
        for layer in self.layers:
            dec_outputs, dec_self_attn, dec_enc_attn = layer(dec_outputs, enc_outputs, dec_self_attn_mask,
                                                             dec_enc_attn_mask)
            dec_self_attns.append(dec_self_attn)
            dec_enc_attns.append(dec_enc_attn)
        return dec_outputs, dec_self_attns, dec_enc_attns


## 10.
class DecoderLayer(nn.Module):
    def __init__(self):
        super(DecoderLayer, self).__init__()
        self.dec_self_attn = MultiHeadAttention()
        self.dec_enc_attn = MultiHeadAttention()
        self.pos_ffn = PoswiseFeedForwardNet(d_model, d_ff)

    def forward(self, dec_inputs, enc_outputs, dec_self_attn_mask, dec_enc_attn_mask):
        dec_outputs, dec_self_attn = self.dec_self_attn(dec_inputs, dec_inputs, dec_inputs, dec_self_attn_mask)
        dec_outputs, dec_enc_attn = self.dec_enc_attn(dec_outputs, enc_outputs, enc_outputs, dec_enc_attn_mask)
        dec_outputs = self.pos_ffn(dec_outputs)
        return dec_outputs, dec_self_attn, dec_enc_attn


class Transformer(nn.Module):
    def __init__(self):
        super(Transformer, self).__init__()
        self.encoder = Encoder()  # 编码层
        self.decoder = Decoder()  # 解码层
        self.projection = nn.Linear(d_model, tgt_vocab_size,
                                    bias=False)  ## 输出层 d_model是我们解码层每个token输出的维度大小，之后会做一个tgt_vocab_size大小的softmax

    def forward(self, enc_inputs, dec_inputs):
        # 这里有两个数据进行输入，一个是enc_inputs形状为[batch_size,src_len]，主要是作为编码段的输入，一个dec_inputs,形状为[batch_size,tgt_len],主要是作为解码端的输入
        # enc_inputs作为输入形状为[batch_size,src_len]，输出由自己的函数内部指定，想要什么指定输出什么，可以是全部tokens的输出，可以是特定每一层的输出，也可以是中间某些参数的输出
        # enc_outputs就是主要的输出，enc_self_attns这里四QK转置相乘之后softmax之后的矩阵值，代表的是每个单词和其他单词之间的相关性;
        enc_outputs, enc_self_attns = self.encoder(enc_inputs)

        # dec_outputs是decoder主要输出，用于后续的linear映射;dec_self_attns类比于enc_self_attens是查看每个单词对decoder中输入的其余单词的相关性;dec_enc_attns是decoder中每个单词对encoder中每个单词的相关性
        dec_outpus, dec_self_attns, dec_enc_attns = self.decoder(dec_inputs, enc_inputs, enc_outputs)

        # dec_outputs做映射到词表大小
        dec_logits = self.projection(dec_outpus)  # dec_logits:[batch_size x src_vocab_size x tgt_cocab_size]
        return dec_logits.view(-1, dec_logits.size(-1)), enc_self_attns, dec_self_attns, dec_enc_attns


if __name__ == '__main__':
    ## 句子的输入部分
    sentences = ['ich mochte ein bier P', 'S i want a beer', 'i want a beer E']

    # Transformer Parameters
    # Padding Should be Zero
    ## 构建词表
    src_vocab = {'P': 0, 'ich': 1, 'mochte': 2, 'ein': 3, 'bier': 4}  # src有源的意思，说明是encoder部分
    src_vocab_size = len(src_vocab)

    tgt_vocab = {'p': 0, 'i': 1, 'want': 2, 'a': 3, 'beer': 4, 's': 5, 'E': 6}  # tgt_vocab是解码器中的词表
    tgt_vocab_size = len(tgt_vocab)

    src_len = 5  # 编码端的输入长度
    tgt_len = 5  # 解码端的输入长度

    ## 模型参数
    d_model = 512  # Embedding Size
    d_ff = 2048  # FeedForward dimension
    d_k = d_v = 64  # dimension of k(=Q),V
    n_layers = 6  # number of Encoder of Decoder Layer
    n_heads = 8  # number of heads in Multi-Head Attention

    model = Transformer()  # 整个深度学习的代码过程，一定要先把整个框架搭建起来，第二个一定要理解整个环节中数据的流动形状。

    criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.Adam(model.parameters(), lr=0.001)

    # enc_inputs,dec_inputs,target_batch = make_batch(sentences)