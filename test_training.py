import sys, unittest, tempfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from train1 import Head, masked_focal_bce, split_train_val_test, add_common_args
from infer import load_head
import argparse
class TrainingTests(unittest.TestCase):
    def test_checkpoint_versions(self):
        for stats in (False,True):
            m=Head(1,3,stats=stats).eval()
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'head.pt'
                torch.save(dict(state=m.state_dict(),n_out=1,n_layers=3,**({'arch':'v2'} if stats else {})),p)
                loaded,_=load_head(p)
                x=torch.randn(2,8,3,768);mask=torch.ones(2,8,dtype=torch.bool)
                torch.testing.assert_close(m(x,mask),loaded(x,mask))
    def test_unknown_labels_ignored(self):
        x=torch.tensor([[1.,2.]],requires_grad=True)
        loss=masked_focal_bce(x,torch.tensor([[1.,-1.]]));loss.backward()
        self.assertEqual(x.grad[0,1].item(),0.)
    def test_patient_disjoint(self):
        g=np.repeat(np.arange(30),3)
        splits=split_train_val_test(np.arange(len(g)),g)
        a,b,c=[set(g[i]) for i in splits]
        self.assertFalse(a&b or a&c or b&c)
    def test_safe_output_defaults(self):
        p=argparse.ArgumentParser();add_common_args(p);args=p.parse_args([])
        self.assertEqual(Path(args.checkpoint_dir).name,'candidate')
if __name__=='__main__':unittest.main()

