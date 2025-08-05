import torch.nn as nn
import torch.nn.functional as F
import torch

# def one_hot(index, classes):
# # index is flatten (during ignore) ##################
#     size = index.size()[:1] + (classes,)
#     view = index.size()[:1] + (1,)
#     #####################################################

#     mask = torch.Tensor(size).fill_(0).cuda()
#     index = index.view(view) 
#     ones = 1.

#     return mask.scatter_(1, index, ones)
def one_hot(index, classes, ignore_index=None):
    size = index.size()[:1] + (classes,)
    view = index.size()[:1] + (1,)
    mask = torch.zeros(size, device=index.device, dtype=torch.float32)
    index = index.view(view)
    if ignore_index is not None:
        # 先构造有效掩码：只有不等于ignore_index的才有效
        valid_mask = (index != ignore_index).expand_as(mask)
        # scatter 可能会有越界问题，需要先把ignore_index替换成0或其他安全值
        safe_index = index.clone()
        safe_index[~valid_mask[:, 0]] = 0  # ignore的替换成0，scatter时不会报错
        mask.scatter_(1, safe_index, 1)
        mask = mask * valid_mask.float()
    else:
        mask.scatter_(1, index, 1)
    return mask


class FocalLoss(nn.Module):

    def __init__(self, gamma=0, eps=1e-7, size_average=True, one_hot=True, ignore=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.eps = eps
        self.size_average = size_average
        self.one_hot = one_hot
        self.ignore = ignore

    def forward(self, input, target):
        '''
        only support ignore at 0
        '''
        B, C, H, W = input.size()
        input = input.permute(0, 2, 3, 1).contiguous().view(-1, C)  # B * H * W, C = P, C 
        target = target.view(-1) #96774
        
        if self.ignore is not None:
            valid = (target != self.ignore)
            input = input[valid]
            target = target[valid]

        if self.one_hot: target = one_hot(target, input.size(1)) 
        probs = F.softmax(input, dim=1)
        probs = (probs * target).sum(1)
        probs = probs.clamp(self.eps, 1. - self.eps)

        log_p = probs.log()

        batch_loss = -(torch.pow((1 - probs), self.gamma)) * log_p

        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()
        return loss

