import layout as t
sources=[
('T. Frerix et al.','Proximal Backpropagation','2017, author manuscript','https://arxiv.org/abs/1706.04638'),
('F. Benzing','Gradient Descent on Neurons and its Link to Approximate Second-order Optimization','ICML 2022','https://proceedings.mlr.press/v162/benzing22a.html'),
('F. Petersen et al.','ISAAC Newton: Input-based Approximate Curvature for Newton’s Method','2023, author manuscript','https://arxiv.org/abs/2305.00604'),
('E. Amid et al.','LocoProp: Enhancing BackProp via Local Loss Optimization','2021, author manuscript','https://arxiv.org/abs/2106.06199'),
('J. Martens and R. Grosse','Optimizing Neural Networks with Kronecker-factored Approximate Curvature','ICML 2015','https://proceedings.mlr.press/v37/martens15.html'),
('R. Xu, J. Li and Y. Lu','On the Width Scaling of Neural Optimizers Under Matrix Operator Norms I: Row/Column Normalization and Hyperparameter Transfer','2026, preprint','https://arxiv.org/abs/2603.09952'),
('S. Deng et al.','RMNP: Row-Momentum Normalized Preconditioning for Scalable Matrix-Based Optimization','2026, preprint','https://arxiv.org/abs/2603.20527'),
('I. Loshchilov and F. Hutter','Decoupled Weight Decay Regularization','2017, author manuscript','https://arxiv.org/abs/1711.05101'),
('K. Jordan','Muon: An optimizer for hidden layers in neural networks','2024, technical post','https://kellerjordan.github.io/posts/muon/'),
('PyTorch contributors','Muon','Reference documentation, main branch','https://docs.pytorch.org/docs/main/generated/torch.optim.Muon.html'),
('H. Xiao, K. Rasul and R. Vollgraf','Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms','2017, dataset paper','https://arxiv.org/abs/1708.07747'),
('Keras contributors','MNIST digits classification dataset','Dataset documentation','https://keras.io/api/datasets/mnist/'),
('T. Clanuwat et al.','Deep Learning for Classical Japanese Literature','2018, dataset paper','https://arxiv.org/abs/1812.01718'),
('ROIS-DS Center for Open Data in the Humanities','Kuzushiji-MNIST','Dataset repository','https://github.com/rois-codh/kmnist'),
('R. Cole and M. Fanty','ISOLET','UCI Machine Learning Repository, dataset','https://doi.org/10.24432/C51G69')]
def bibliography():
    t.page('References','Links lead to the publisher, original author record, official documentation or dataset. Archive dates refer to first posting. A technical post or preprint carries no presumption of peer review.')
    for i,(name,title,year,url) in enumerate(sources,1):
        t.text(48,t.y,f'[{i}]',9,'b',t.col)
        for a in t.simpleSplit(name+'. '+title+'.','s',9.2,484):
            t.text(76,t.y,a,9.2,'s');t.y-=12.5
        if 'arxiv' in url:url='https://doi.org/10.48550/arXiv.'+url.split('/')[-1]
        z=year+'    /    '+url[8:]
        t.text(76,t.y,z,8.15,'b',t.col)
        t.c.linkURL(url,(76,t.y-3,557,t.y+10),relative=0,thickness=0)
        t.y-=18.8
