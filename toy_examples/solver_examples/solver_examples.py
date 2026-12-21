#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Example solvers for the toy examples."""

import time

import numpy as np
import numpy.typing as npt

from surrDAMH.solvers import Solver


class Solver_illustrative_local(Solver):
    def __init__(self, solver_id=0, output_dir=None, sleep_time=0.0):
        self.no_parameters = 2
        self.no_observations = 1
        self.sleep_time = sleep_time

    def set_parameters(self, parameters: npt.NDArray):
        self.x = parameters[0]
        self.y = parameters[1]

    def get_observations(self):
        res = (self.x**2-self.y)*(np.log((self.x-self.y)**2+1))
        time.sleep(self.sleep_time)
        return np.array([res])


class Solver_linela2exp_local(Solver):
    def __init__(self, f=-0.1, length=1.0, m=0.5, solver_id=0, output_dir=None):
        self.f = f
        self.L = length
        self.M = m
        self.no_parameters = 2
        self.no_observations = 1

    def set_parameters(self, parameters: npt.NDArray):
        self.k1 = np.exp(parameters[0])
        self.k2 = np.exp(parameters[1])

    def get_observations(self):
        D1 = (self.f*self.L)/self.k2
        C1 = D1*self.k2/self.k1
        D2 = -self.f/(2*self.k1)*(self.M*self.M)+C1*self.M+self.f/(2*self.k2)*(self.M*self.M)-D1*self.M
        uL = -self.f/(2*self.k2)*(self.L*self.L)+D1*self.L+D2
        return np.array(object=[uL])


class NonlinearGeneric(Solver):
    def __init__(self, solver_id=0, no_parameters=3, no_observations=3,  output_dir=None, sleep: float = 0.0):
        self.no_parameters = no_parameters
        self.no_observations = no_observations
        self.sleep = sleep

    def set_parameters(self, parameters: npt.NDArray):
        self.par = parameters

    def get_observations(self):
        val = np.inf
        time.sleep(self.sleep)
        for i in range(self.no_parameters):
            linear_function = np.sum(self.par[:i]) + np.sum(self.par[i+1:]) - self.par[i]
            val = np.min([val, linear_function])
        return val*np.ones((self.no_observations,))


class LinearGaussianSolver(Solver):
    """
    Linear forward model, no_parameters = 2, no_observations = 2.
    observation = A @ parameters, with a fixed A = [[1, 0.5], [0, 1]].
    Genuinely linear (not just piecewise/approximately), so with a Gaussian prior and
    additive Gaussian noise the posterior has a closed form -- useful as a
    toy problem to check that the sampler reproduces the right answer.
    """

    def __init__(self, solver_id=0, output_dir=None):
        self.no_parameters = 2
        self.no_observations = 2
        self.A = np.array([[1.0, 0.5], [0.0, 1.0]])

    def set_parameters(self, parameters: npt.NDArray):
        self.par = np.asarray(parameters, dtype=float)

    def get_observations(self):
        return self.A @ self.par
