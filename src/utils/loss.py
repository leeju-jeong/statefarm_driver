import torch
import torch.nn as nn
import torch.nn.functional as F


class LogLoss(nn.Module):
    """
    Multi-class logarithmic loss (대회 평가 방식과 동일)
    확률 클리핑 적용: max(min(p, 1-10^-15), 10^-15)
    """
    def __init__(self, eps=1e-15):
        super(LogLoss, self).__init__()
        self.eps = eps
    
    def forward(self, outputs, labels):
        # Softmax로 확률 변환
        probs = F.softmax(outputs, dim=1)
        
        # 확률 클리핑 (평가 방식과 동일)
        probs = torch.clamp(probs, min=self.eps, max=1 - self.eps)
        
        # Log 확률 계산
        log_probs = torch.log(probs)
        
        # NLL Loss: -log(p_ij) where y_ij = 1
        loss = F.nll_loss(log_probs, labels, reduction='mean')
        
        return loss


