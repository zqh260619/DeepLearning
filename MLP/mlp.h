#pragma once

#include<iostream>
#include<random>
#include<vector>
#include<initializer_list>
#include<cmath>
#include<algorithm>

#include"../LinearAlgebra/matrix.h"

namespace MLP
{
	using LinearAlgebra::Matrix;
	using func_type = float(*)(float);
	using matrix_func_type = float(*)(const Matrix&, const Matrix&);
	using d_matrix_func_type = Matrix(*)(const Matrix&, const Matrix&);

	struct ActFn
	{
		func_type f = nullptr;
		func_type df = nullptr;

		float operator()(float x) const { return f(x); }
		float grad(float x) const { return df(x); }

	};

	extern const ActFn relu_fn;
	extern const ActFn sigmoid_fn;

	struct LossFN
	{
		matrix_func_type f = nullptr;
		d_matrix_func_type df = nullptr;

		float operator()(const Matrix& pred,const Matrix& target) const { return f(pred,target); }
		Matrix grad(const Matrix& pred, const Matrix& target) const { return df(pred,target); }
	};

	extern const LossFN cross_entropy;

	//class layer
	//{
	//public:
	//	layer() = delete;
	//	~layer() = default;

	//private:

	//};

	class mlp
	{
	public:
		enum distribution_type { normal, uniform };
		enum initialization_type { He, Xavier };

		mlp() = delete;
		mlp(std::initializer_list<int> layer_sizes, std::initializer_list<ActFn> activation_funcs);
		~mlp() = default;

		void set_values(distribution_type dist_type, initialization_type init_type);
		const Matrix& forward(const Matrix& input);
		void backward(const Matrix& output, const Matrix& target, float learning_rate);
		float loss(const Matrix& output, const Matrix& target, LossFN loss_fn) const;

	private:
		std::vector<Matrix> weights;
		std::vector<Matrix> biases;
		std::vector<ActFn> activation_functions;
		std::vector<Matrix> layers;
		size_t num_layers;

	};

}
