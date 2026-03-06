import torch
import torch.nn as nn

class Self_Attn(nn.Module):
    def __init__(self,in_dim):
        super(Self_Attn,self).__init__()
        self.chanel_in = in_dim
        # self.activation = activation
        self.query_conv = nn.Conv2d(in_channels = in_dim , out_channels = int(in_dim//8) , kernel_size= 1)
        self.key_conv = nn.Conv2d(in_channels = in_dim , out_channels = int(in_dim//8) , kernel_size= 1)
        self.value_conv = nn.Conv2d(in_channels = in_dim , out_channels = int(in_dim//8), kernel_size= 1)
        self.conv = nn.Conv2d(in_channels = in_dim//8 , out_channels = in_dim, kernel_size= 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    def forward(self,x):
        [m_batchsize,C,width ,height] = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0,2,1) # B X CX(N)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width*height) # B X C x (*W*H)
        energy = torch.bmm(proj_query, proj_key) # transpose check
        attention = self.softmax(energy) # BX (N) X (N)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width*height) # B X C X N
        out = torch.bmm(proj_value,attention.permute(0, 2, 1) )
        out = out.reshape(m_batchsize, C//8, width, height)
        out = self.conv(out)
        out = self.gamma * out + x
        return out

class Equation_RK2(nn.Module):
    def __init__(self, inplanes):
        super(Equation_RK2, self).__init__()
        # self.G_RK2 = nn.Sequential(
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(num_parameters=inplanes)
        # )
        self.Gv2_RK2 = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        )
        # self.Gv3_RK2 = nn.Sequential(
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        # )
        
    def forward(self, x):
        x1 = self.Gv2_RK2(x)
        x2 = x + x1
        x2 = self.Gv2_RK2(x2)
        out = x + x1/2 + x2/2
        return out
    
class Equation_RK3(nn.Module):
    def __init__(self, inplanes):
        super(Equation_RK3, self).__init__()
        self.Gv2_RK3 = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        )
    def forward(self, x):
        x1 = self.Gv2_RK3(x)
        x2 = x + x1/2
        x2 = self.Gv2_RK3(x2)
        x3 = x + 2*x2 - x1
        x3 = self.Gv2_RK3(x3)
        out = x + x1/6 + x2*2/3 + x3/6
        return out
    
class Equation_RK3_atten(nn.Module):
    def __init__(self, inplanes):
        super(Equation_RK3_atten, self).__init__()
        # self.G_RK3 = nn.Sequential(
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU()
        # )
        self.self_atten = Self_Attn(inplanes)
        # self.Gv3_RK3 = nn.Sequential(
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        # )
        
    def forward(self, x):
        x1 = self.self_atten(x)
        x2 = x + x1/2
        x2 = self.self_atten(x2)
        x3 = x + 2*x2 - x1
        x3 = self.self_atten(x3)
        out = x + x1/6 + x2*2/3 + x3/6
        return out
    
class Equation_RK2_parallel(nn.Module):
    def __init__(self, inplanes):
        super(Equation_RK2_parallel, self).__init__()
        # self.G_RK2 = nn.Sequential(
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(num_parameters=inplanes)
        # )
        self.Gv2_RK2 = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        )
        # self.Gv3_RK2 = nn.Sequential(
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        # )
        self.downsample = nn.Conv2d(in_channels=inplanes,out_channels=2*inplanes,kernel_size=3,stride=1,padding=1)
        
    def forward(self, x):
        x1 = self.Gv2_RK2(x)
        x2 = x + x1
        x2 = self.Gv2_RK2(x2)
        out = x + x1/2 + x2/2
        out = self.downsample(out)
        return out 
    
class Equation_RK3_parallel(nn.Module):
    def __init__(self, inplanes):
        super(Equation_RK3_parallel, self).__init__()
        # self.G_RK3 = nn.Sequential(
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU()
        # )
        self.Gv2_RK3 = nn.Sequential(
            nn.PReLU(),
            nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        )
        # self.Gv3_RK3 = nn.Sequential(
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1),
        #     nn.PReLU(),
        #     nn.Conv2d(in_channels=inplanes,out_channels=inplanes,kernel_size=3,stride=1,padding=1)
        # )
        self.downsample = nn.Conv2d(in_channels=inplanes,out_channels=2*inplanes,kernel_size=3,stride=2,padding=1)
        
    def forward(self, x):
        x1 = self.Gv2_RK3(x)
        x2 = x + x1/2
        x2 = self.Gv2_RK3(x2)
        x3 = x + 2*x2 - x1
        x3 = self.Gv2_RK3(x3)
        out = x + x1/6 + x2*2/3 + x3/6
        out = self.downsample(out)
        return out


if __name__=='__main__':
    t1 = torch.rand(16,1024,16,8)
    net = Equation_RK3_atten(1024)
    out = net(t1)
    print(out.shape)