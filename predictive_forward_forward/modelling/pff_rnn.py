import os
import torch
import torch.nn as nn
from typing import Callable
from torch.autograd import Variable
from competition_matrix import create_competition_matrix
from .activation_fcn import temp_softmax, Relu
from .utils import clip_fx, load_theta_g, load_config, load_theta_r


def normalize(z_state, a_scale=1.0):
    '''
    Internal routine for normalizing state vector/matrix "z_state"
    '''
    eps = 1e-8
    L2 = torch.norm(z_state, 2, 1, keepdims=True)
    z_state = z_state / (L2 + eps)
    return z_state * a_scale


def compute_goodness(z, thr):
    """
    Calculates the "goodness" of an activation vector.

    Args:
        z: activation vector/matrix
        thr: goodness threshold

    Returns:
        goodness scalar of z
    """
    z_sqr = torch.square(z)
    delta = torch.sum(z_sqr, 1, keepdim=True)
    delta = -delta + thr
    eps = 1e-5
    prob = torch.sigmoid(delta)
    prob = torch.clip(prob, eps, 1.0-eps)
    return prob, delta


def compute_loss(z, lab, thr, keep_batch=False):
    """
     Calculates the local loss of an activation vector.

     Args:
         z: activation vector/matrix (vector/matrix)
         lab: data "type" binary label (1 for pos, 0 for neg) (vector/matrix)
         thr: goodness threshold

     Returns:
         goodness scalar of z
     """
    prob, logit = compute_goodness(z, thr)
    CE = torch.max(prob, 0) - logit * lab + \
        torch.log(1. + torch.exp(-torch.abs(logit)))
    L = torch.sum(CE, 1, keepdim=True)
    if keep_batch:
        return L
    return torch.mean(L)


class PredictiveBranch(torch.nn.Module):
    def __init__(self, args, g_optim_factory: Callable[[list[torch.nn.parameter.Parameter]], torch.optim.Optimizer]) -> None:
        super(PredictiveBranch, self).__init__()

        self.fx = lambda x: Relu(x)  # internatal activation function
        self.gfx = lambda x: Relu(x)  # generative activation output function
        self.ofx = clip_fx  # predictive activation output function
        self.init_args(args)
        self.init_theta_g()
        if g_optim_factory:
            self.optim = g_optim_factory(self.theta_g)
        else:
            self.optim = torch.optim.Adam(self.theta_g, lr=0.00025)

    def init_args(self, args):
        self.x_dim = args["x_dim"]
        self.y_dim = args["y_dim"]
        self.n_units = args.get("n_units") or 2000
        self.g_units = args.get("g_units") or 20
        self.beta = args.get("beta") or 0.025

    def init_theta_g(self):
        if theta_g is None:
            self.Gy = torch.nn.Parameter(
                torch.Tensor(self.g_units, self.n_units))
            self.G2 = torch.nn.Parameter(
                torch.Tensor(self.n_units, self.n_units))
            self.G1 = torch.nn.Parameter(
                torch.Tensor(self.n_units, self.x_dim))
            theta_g = [self.Gy, self.G1, self.G2]
            map(lambda x: nn.init.uniform_(x), theta_g)
        self.theta_g = theta_g
        self.z_g = None  # the top-most generative latent state
        self.z1 = None
        self.z0_hat = None

    def sample(self, n_s=0, z=None, y=None):
        """
        Samples the generative circuit within this current neural system.

        Args:
            n_s: number of samples to synthesize/confabulate
            z: top-most externally produced input sample (from a prior); (vector/matrix)
            y: sensory class label (vector/matrix)

        Returns:
            samples of the bottom-most sensory layer
        """
        if z is None:
            eps_sigma = 0.05
            # eps = tf.random.normal([y.shape[0],self.n_units], 0.0, eps_sigma) #* 0
            z_in = normalize(self.gfx(y))
            z2 = self.gfx(torch.matmul(z_in, self.Gy))
        else:
            z2 = self.gfx(z)
        z1 = self.gfx(torch.matmul(normalize(z2), self.G2))
        z0 = self.ofx(torch.matmul(normalize(z1), self.G1))
        return z0

    def reset_z_g(self, x):
        self.z_g = torch.nn.Parameter(torch.Tensor((x.shape[0], self.g_units)))

    def update_generator(self, x, y, z_lat,  reg_lambda=0.0001, grad_f=True):
        '''
        Internal routine for adjusting synapses of generative circuit
        '''
        z0 = x
        z1 = z_lat[0]
        z2 = z_lat[1]
        eps_sigma = self.eps_g  # 0.025 #0.055 # 0.05 #0.02 #0.1
        eps1 = torch.normal(0.0, eps_sigma, (x.shape[0], self.n_units))
        eps2 = torch.normal(0.0, eps_sigma, (x.shape[0], self.n_units))

        # with tf.GradientTape(persistent=True) as tape:
        z3_bar = self.gfx(self.z_g)
        z2_hat = torch.matmul(normalize(z3_bar), self.Gy)  # + self.c
        # z2_hat = self.fx(tf.matmul(self.z_g,self.Gy))
        z2_bar = self.gfx(z2_hat)  # z2 #self.fx(z2 + eps2)

        # Block grad to flow into repr. model
        with torch.no_grad():
            z1_no_grad = normalize(self.gfx(z2 + eps2))
        z1_hat = torch.matmul(z1_no_grad, self.G2)  # + self.c2
        z1_bar = self.gfx(z1_hat)  # z1 #self.fx(z1 + eps1)

        # Block grad to flow into repr. model
        with torch.no_grad():
            z0_no_grad = normalize(self.gfx(z1 + eps1))
        z0_hat = self.ofx(torch.matmul(z0_no_grad, self.G1))  # + self.c1

        # Compute Errors and Losses between repr. and gen. model layers
        e2 = z2_bar - z2  # _bar
        L2 = torch.mean(torch.sum(torch.square(e2), 1, keepdim=True))
        e1 = z1_bar - z1  # _bar
        L1 = torch.mean(torch.sum(torch.sqrt(e1), 1, keepdim=True))
        e0 = z0_hat - z0
        L0 = torch.mean(torch.sum(torch.sqrt(e0), 1, keepdim=True))

        reg = 0.0
        if reg_lambda > 0.0:  # weight decay
            reg = (torch.norm(self.G1) + torch.norm(self.G2) +
                   torch.norm(self.Gy)) * reg_lambda

        # Losses at each layer
        L = L2 + L1 + L0 + reg
        Lg = L2 + L1 + L0

        # Commented out, can be done by optimizer
        # if grad_f == True:
        #     delta = tape.gradient(L, self.theta_g)
        #     bound = 1.0  # 5.0 # 1.0
        #     for l in range(len(delta)):
        #         # clip update by projection
        #         delta[l] = tf.clip_by_value(delta[l], -bound, bound)
        #     opt.apply_gradients(zip(delta, self.theta_g))

        if grad_f:
            L.backward()

            # Clipping Gradients, maybe this is also a feature of optimizers
            with torch.no_grad():
                for param in self.theta_g:
                    param.grad = torch.clip(param.grad, -1.0, 1.0)
                    # param -= grad
                    # Zero out computed gradients
                    # param.grad.zero_()
            self.optim.step()
            self.optim.zero_grad()

        d_z = self.z_g.grad
        # d_z = tape.gradient(L2, self.z_g)
        self.z_g.data.sub_(d_z * self.beta)
        d_z.zero_()
        # self.z_g.assign(self.z_g - d_z * self.beta)

        return Lg, z0_hat  # return generative loss


class RepresentationRNN(torch.nn.module):

    def __init__(self, args) -> None:
        super(RepresentationRNN, self).__init__()
        if args is None:
            raise Exception("No model arguments provided")

        self.fx = lambda x: Relu(x)  # internatal activation function
        self.gfx = lambda x: Relu(x)  # generative activation output function
        self.ofx = clip_fx  # predictive activation output function
        self.init_args(args)
        self.init_theta_r()

    def init_args(self, args):
        self.seed = args.get("seed") or 69
        self.x_dim = args["x_dim"]
        self.y_dim = args["y_dim"]
        self.n_units = args.get("n_units") or 2000
        self.g_units = args.get("g_units") or 20
        self.K = args.get("K") or 10
        self.beta = args.get("beta") or 0.025
        self.gen_gamma = 1.0
        self.rec_gamma = 1.0
        self.thr = args.get("thr") or 3.0
        self.alpha = args.get("alpha") or 0.3
        self.y_scale = 5.0
        self.eps_r = args.get("eps_r") or 0.01
        self.eps_g = args.get("eps_g") or 0.025

    def init_theta_r(self):
        self.M1 = torch.nn.Parameter(create_competition_matrix(
            self.n_units, n_blocks=10), requires_grad=False)
        self.M2 = torch.nn.Parameter(create_competition_matrix(
            self.n_units, n_blocks=10), requires_grad=False)

        self.b1 = torch.nn.Parameter(torch.Tensor(1, self.n_units))
        self.b2 = torch.nn.Parameter(torch.Tensor(1, self.n_units))
        self.W1 = torch.nn.Parameter(torch.Tensor(self.x_dim, self.n_units))
        self.V2 = torch.nn.Parameter(torch.Tensor(self.n_units, self.n_units))
        self.W2 = torch.nn.Parameter(torch.Tensor(self.n_units, self.n_units))
        self.v = torch.nn.Parameter(torch.Tensor(self.y_dim, self.n_units))
        self.w = torch.nn.Parameter(torch.Tensor(self.n_units, self.y_dim))
        self.b = torch.nn.Parameter(torch.Tensor(1, self.y_dim))

        self.L1 = torch.nn.Parameter(torch.Tensor(self.n_units, self.n_units))
        self.L2 = torch.nn.Parameter(torch.Tensor(self.n_units, self.n_units))

        nn.init.uniform_(self.L1, 0.0, 0.05)
        nn.init.uniform_(self.L2, 0.0, 0.05)

        theta_r = [self.L1, self.L2, self.b1, self.b2,
                   self.W1, self.W2, self.V2, self.v, self.w, self.b]
        map(lambda x: nn.init.orthogonal_(x), theta_r[2:-1])
        self.theta_r = theta_r

    def forward(self, x):
        """
        Forward propagates x thru rep circuit

        Args:
            x: sensory input (vector/matrix)
        Returns:
            list of layer-wise activities
        """
        # fx = _relu
        # ofx = clip_fx
        # gfx = _relu
        z1 = self.fx(torch.matmul(normalize(x), self.W1) + self.b1)
        z2 = self.fx(torch.matmul(normalize(z1), self.W2) + self.b2)
        z3 = temp_softmax(torch.matmul(normalize(z2), self.w) + self.b)
        return [z1, z2, z3]

    def classify(self, x):
        """
        Categorizes sensory input x

        Args:
            x: sensory input (vector/matrix)

        Returns:
            y_hat, probability distribution over labels (vector/matrix)
        """
        z = self.forward(x)
        # y_hat = z[len(z)-1]
        y_hat = z[-1]
        return y_hat


class PredictiveFFNetwork:

    def __init__(self, args, predictive_model, generative_model) -> None:
        self.pred_model = predictive_model
        self.gen_model = generative_model
        self.args = args

    def infer(self, x, y, lab, z_lat, K, opt=None, g_opt=None, reg_lambda=0.0, zero_y=False, g_reg_lambda=0.0):
        # def forward(self, x, y, lab, z_lat, K, opt=None, g_opt=None, reg_lambda=0.0, zero_y=False, g_reg_lambda=0.0):
        """
        Simulates the PFF intertwined inference-and-learning process for
        the underlying dual-circuit system.

        Args:
            x: sensory input (vector/matrix)
            y: sensory class label (vector/matrix)
            lab: data "type" binary label (1 for pos, 0 for neg) (vector/matrix)
            z_lat: list of initial conditions for model's representation activities
                   (usually provided by an initial forward pass with .forward(x) )
            K: number of simulation steps
            opt: rep circuit optimizer
            g_opt: gen circuit optimizer
            reg_lambda: regularization coefficient (for representation synapses)
            zero_y: "zero out" the y-vector top-down context
            g_reg_lambda: regularization coefficient (for generative synapses)

        Returns:
            (global energy value (goodness + regularization), label distribution matrix,
             generative loss, x reconstruction)
        """
        if self.rec_gamma > 0.0:
            self.theta = [self.L1, self.L2, self.b1, self.b2,
                          self.W1, self.W2, self.V2, self.v, self.w, self.b]
        else:
            self.theta = [self.b1, self.b2, self.W1,
                          self.W2, self.V2, self.v, self.w, self.b]

        calc_grad = False
        if opt is not None:
            calc_grad = True

        # update generative model
        # self.z_g = tf.Variable(tf.zeros([x.shape[0], self.g_units]))
        self.z_g = torch.zeros([x.shape[0], self.g_units])
        for k in range(K):
            # update representation model
            z_lat, L, delta = self.step(x, y, lab, z_lat, calc_grad=calc_grad,
                                        zero_y=zero_y, reg_lambda=reg_lambda)
            if opt is not None:  # update synapses
                bound = 1.0  # 5.0 # 1.0
                for l in range(len(delta)):
                    # clip update by projection
                    delta[l] = torch.clip(delta[l], -bound, bound)
                opt.apply_gradients(zip(delta, self.theta))
            if self.gen_gamma > 0.0:  # update generative model
                grad_f = True  # False
                Lg, x_hat = self.update_generator(
                    x, y, z_lat, g_opt, reg_lambda=g_reg_lambda, grad_f=grad_f)
            else:
                Lg = 0.0
                x_hat = x * 0

        y_hat = z_lat[-1]
        return L, y_hat, Lg, x_hat

    def step(self, x, y, lab, z_lat, calc_grad=False, zero_y=False, reg_lambda=0.0):
        '''
        Internal full simulation step routine (inference and credit assignment)
        '''
        y_ = y * self.y_scale
        Npos = tf.reduce_sum(lab)

        eps_sigma = self.eps_r  # 0.01 #0.05 # kmnist
        # eps_sigma = 0.025 # mnist
        eps1 = tf.random.normal(
            [x.shape[0], self.n_units], 0.0, 1.0) * eps_sigma
        eps2 = tf.random.normal(
            [x.shape[0], self.n_units], 0.0, 1.0) * eps_sigma

        with tf.GradientTape() as tape:
            z1_tm1 = tf.stop_gradient(z_lat[0])
            z2_tm1 = tf.stop_gradient(z_lat[1])

            z1 = tf.matmul(self.normalize(x), self.W1) + \
                tf.matmul(self.normalize(z2_tm1), self.V2) + self.b1 + eps1
            if self.rec_gamma > 0.0:
                L1 = tf.nn.relu(self.L1)
                L1 = L1 * self.M1 * \
                    (1. - tf.eye(self.L1.shape[0])) - \
                    L1 * tf.eye(self.L1.shape[0])
                z1 = z1 - tf.matmul(z1_tm1, L1) * self.rec_gamma
            z1 = self.fx(z1) * (1.0 - self.alpha) + z1_tm1 * self.alpha

            z2 = tf.matmul(self.normalize(z1_tm1), self.W2) + \
                tf.matmul(y_, self.V) + self.b2 + eps2
            if self.rec_gamma > 0.0:
                L2 = tf.nn.relu(self.L2)
                L2 = L2 * self.M2 * \
                    (1. - tf.eye(self.L2.shape[0])) - \
                    L2 * tf.eye(self.L2.shape[0])
                z2 = z2 - tf.matmul(z2_tm1, L2) * self.rec_gamma
            z2 = self.fx(z2) * (1.0 - self.alpha) + z2_tm1 * self.alpha

            # tf.nn.softmax(tf.matmul(self.normalize(z2),self.W) + self.b)
            z3 = softmax(tf.matmul(self.normalize(z2_tm1), self.W) + self.b)

            # calc loss
            L1 = self.calc_loss(z1, lab, thr=self.thr)
            L2 = self.calc_loss(z2, lab, thr=self.thr)
            if zero_y == True:
                L3 = tf.reduce_sum(-tf.reduce_sum(y_ *
                                   tf.math.log(z3), axis=1, keepdims=True)) * 0
            else:
                L3 = tf.reduce_sum(-tf.reduce_sum(y_ * tf.math.log(z3)
                                   * lab, axis=1, keepdims=True) * lab)
                L3 = L3 / Npos
            reg = 0.0
            if reg_lambda > 0.0:  # weight decay
                reg = (tf.norm(self.W1) + tf.norm(self.W2) + tf.norm(self.V2) +
                       tf.norm(self.V) + tf.norm(self.W)) * reg_lambda
            L = L3 + L2 + L1 + reg
        Lg = L2 + L1
        delta = None
        if calc_grad == True:
            delta = tape.gradient(L, self.theta)
        return [z1, z2, z3], Lg, delta
