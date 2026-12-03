#include"pch.h"
#include"matrix.h"

namespace LinearAlgebra
{
	Matrix Matrix::calculate(func_type func) const
	{
		Matrix result(rows_, cols_);

		for (size_t i = 0; i < this->size_; ++i)
		{
			result.data_[i] = func(this->data_[i]);
		}
		return result;
	}

	void Matrix::set_random_normal(float mu, float sigma, std::mt19937& gen)
	{
		std::normal_distribution<float> dist(mu, sigma);

		for (auto& i : data_)
		{
			i = dist(gen);
		}
	}

	void Matrix::set_random_uniform(float min, float max, std::mt19937& gen)
	{
		std::uniform_real_distribution<float> dist(min, max);

		for (auto& i : data_)
		{
			i = dist(gen);
		}
	}

	Matrix Matrix::operator+(const Matrix& other) const
	{
		if (this->rows_ != other.rows_ || this->cols_ != other.cols_)
		{
			throw std::invalid_argument("Incompatible matrix dimensions");
		}

		Matrix result(rows_, cols_);

		for (size_t i = 0; i < this->size_; ++i)
		{
			result.data_[i] = this->data_[i] + other.data_[i];
		}
		return result;
	}

	Matrix Matrix::operator-() const
	{
		Matrix result(rows_, cols_);
		for (size_t i = 0; i < this->size_; ++i)
		{
			result.data_[i] = -this->data_[i];
		}
		return result;
	}

	Matrix Matrix::operator*(float scalar) const
	{
		Matrix result(rows_, cols_);
		for (size_t i = 0; i < this->size_; ++i)
		{
			result.data_[i] = this->data_[i] * scalar;
		}
		return result;
	}

	Matrix Matrix::operator*(const Matrix& other) const
	{
		if (this->cols_ != other.rows_)
		{
			throw std::invalid_argument("Incompatible matrix dimensions");
		}

		Matrix result(this->rows_, other.cols_);

		for (size_t i = 0; i < this->rows_; ++i)
		{
			for (size_t j = 0; j < other.cols_; ++j)
			{
				float sum = 0.0f;
				for (size_t k = 0; k < this->cols_; ++k)
				{
					sum += (*this)(i, k) * other(k, j);
				}
				result(i, j) = sum;
			}
		}
		return result;
	}

	Matrix Matrix::transpose() const
	{
		Matrix result(cols_, rows_);
		for (size_t i = 0; i < rows_; ++i)
		{
			for (size_t j = 0; j < cols_; ++j)
			{
				result(j, i) = (*this)(i, j);
			}
		}
		return result;
	}

	Matrix Matrix::hadamard(const Matrix& other) const
	{
		if (this->rows_ != other.rows_ || this->cols_ != other.cols_)
			throw std::invalid_argument("Incompatible matrix dimensions for Hadamard product");
		Matrix result(rows_, cols_);
		for (size_t i = 0; i < this->size_; ++i)
		{
			result.data_[i] = this->data_[i] * other.data_[i];
		}
		return result;
	}

}