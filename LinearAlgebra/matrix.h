#pragma once

#include<vector>
#include<iterator>
#include<stdexcept>
#include<random>
#include<iostream>

namespace LinearAlgebra
{
	class Matrix
	{
	public:
		using func_type = float(*)(float);

		Matrix() = delete;
		Matrix(size_t rows, size_t cols) :
			rows_(rows), cols_(cols), data_(rows* cols, 0.0f), size_(rows* cols) {}
		Matrix(const Matrix& other) = default;
		Matrix(Matrix&& other) noexcept = default;
		Matrix& operator=(const Matrix& other) = default;
		Matrix& operator=(Matrix&& other) noexcept = default;
		~Matrix() = default;

		float& operator()(size_t row, size_t col) { return data_[get_index(row, col)]; }
		const float& operator()(size_t row, size_t col) const { return data_[get_index(row, col)]; }

		Matrix calculate(func_type func) const;
		void set_random_normal(float mu, float sigma, std::mt19937& gen);
		void set_random_uniform(float min, float max, std::mt19937& gen);
		size_t rows() const { return rows_; }//行数
		size_t cols() const { return cols_; }//列数
		Matrix transpose() const;
		Matrix hadamard(const Matrix& other) const;

		Matrix operator+(const Matrix& other) const;
		Matrix operator-() const;
		Matrix operator-(const Matrix& other) const { return *this + (-other); }
		Matrix operator*(float scalar) const;
		Matrix operator*(const Matrix& other) const;
		Matrix& operator+=(const Matrix& other) { *this = *this + other; return *this; }
		Matrix& operator-=(const Matrix& other) { *this = *this - other; return *this; }
		Matrix& operator*=(float scalar) { *this = *this * scalar; return *this; }
		Matrix& operator*=(const Matrix& other) { *this = *this * other; return *this; }
		std::ostream& operator<<(std::ostream& os) const
		{
			for (size_t i = 0; i < rows_; ++i)
			{
				for (size_t j = 0; j < cols_; ++j)
				{
					os << (*this)(i, j) << " ";
				}
				os << std::endl;
			}
			return os;
		}
		friend std::ostream& operator<<(std::ostream& os, const Matrix& matrix) { return matrix << os; }

	private:
		size_t rows_, cols_;
		size_t size_;//total size of the matrix
		std::vector<float> data_;

		size_t get_index(size_t row, size_t col) const
		{
			if (row >= rows_ || col >= cols_)
			{
				throw std::out_of_range("Matrix index out of bounds");
			}
			return row * cols_ + col;
		}

	};

}
