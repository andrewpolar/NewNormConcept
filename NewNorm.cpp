// Concept: Andrew Polar, Mike Poluektov
// All published in journals; details on OpenKAN.org
// The acronym KANKAN is not related to entertainment — it stands for
// Kolmogorov-Arnold Networks KAczmarz-Newton.

// License
// If the end user somehow manages to make billions of US dollars using this code,
// and happens to meet the developer begging for change outside a McDonald's,
// he or she is under no obligation to buy the developer a sandwich.

// Symmetry Clause
// Likewise, if the developer becomes rich and famous by publishing this code,
// and meets an unfortunate end user who went bankrupt using it,
// the developer is also under no obligation to buy the end user a sandwich.

// Licensing terms can be discussed and adjusted upon request.

// Responsibility Clause
// End users are encouraged to report issues.
// The developer will make a best-effort attempt to address reported problems.
// Contact information is available on OpenKAN.org.

// Release date: 4/27/2026

// The target of this test is a new way of normalization Urysohn values in layers.

#include <iostream>
#include <cmath>
#include <algorithm>
#include <vector>
#include <random>

double Pearson(const std::vector<double>& x, const std::vector<double>& y) {
	int len = (int)x.size();
	double xmean = 0.0;
	double ymean = 0.0;
	for (int i = 0; i < len; ++i) {
		xmean += x[i];
		ymean += y[i];
	}
	xmean /= len;
	ymean /= len;

	double covariance = 0.0;
	for (int i = 0; i < len; ++i) {
		covariance += (x[i] - xmean) * (y[i] - ymean);
	}

	double stdX = 0.0;
	double stdY = 0.0;
	for (int i = 0; i < len; ++i) {
		stdX += (x[i] - xmean) * (x[i] - xmean);
		stdY += (y[i] - ymean) * (y[i] - ymean);
	}
	stdX = sqrt(stdX);
	stdY = sqrt(stdY);
	return covariance / stdX / stdY;
}

///////////// Determinat dataset
std::vector<std::vector<double>> GenerateInput(int nRecords, int nFeatures, double min, double max) {
	std::mt19937 rng(static_cast<unsigned>(time(nullptr)));
	std::uniform_real_distribution<double> dist(min, max);
	std::vector<std::vector<double>> x(nRecords);
	for (int i = 0; i < nRecords; ++i) {
		x[i] = std::vector<double>(nFeatures);
		for (int j = 0; j < nFeatures; ++j) {
			x[i][j] = dist(rng);
		}
	}
	return x;
}
double determinant(const std::vector<std::vector<double>>& matrix) {
	size_t n = (int)matrix.size();
	if (n == 1) {
		return matrix[0][0];
	}
	if (n == 2) {
		return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0];
	}
	double det = 0.0;
	for (size_t col = 0; col < n; ++col) {
		std::vector<std::vector<double>> subMatrix(n - 1, std::vector<double>(n - 1));
		for (size_t i = 1; i < n; ++i) {
			int subCol = 0;
			for (size_t j = 0; j < n; ++j) {
				if (j == col) continue;
				subMatrix[i - 1][subCol++] = matrix[i][j];
			}
		}
		det += (col % 2 == 0 ? 1 : -1) * matrix[0][col] * determinant(subMatrix);
	}
	return det;
}
double ComputeDeterminant(const std::vector<double>& input, int N) {
	std::vector<std::vector<double>> matrix(N, std::vector<double>(N, 0.0));
	int cnt = 0;
	for (int i = 0; i < N; ++i) {
		for (int j = 0; j < N; ++j) {
			matrix[i][j] = input[cnt++];
		}
	}
	return determinant(matrix);
}
std::vector<double> ComputeDeterminantTarget(const std::vector<std::vector<double>>& x, int nMatrixSize) {
	size_t nRecords = (int)x.size();
	std::vector<double> target(nRecords);
	size_t counter = 0;
	while (true) {
		target[counter] = ComputeDeterminant(x[counter], nMatrixSize);
		if (++counter >= nRecords) break;
	}
	return target;
}
//End of determinant

struct Function {
	std::vector<double> f;
	double xmin;
	double xmax;
	double deltax;
	double offset;
	int index;
};

void InitializeFunction(Function& F, int nPoints,
	double xmin, double xmax, double fmin, double fmax, std::mt19937& rng) {

	F.f.resize(nPoints);
	std::uniform_real_distribution<double> dist(fmin, fmax);
	for (int j = 0; j < nPoints; ++j) {
		F.f[j] = dist(rng);
	}
	F.xmin = xmin;
	F.xmax = xmax;

	double gap = 0.01 * (F.xmax - F.xmin);
	F.xmin -= gap;
	F.xmax += gap;
	F.deltax = (F.xmax - F.xmin) / (nPoints - 1);
}

double Compute(double x, Function& F) {
	double R = (x - F.xmin) / F.deltax;
	F.index = (int)(R);
	if (F.index < 0 || F.index >(int)F.f.size() - 2) {
		printf("Fatal: violation of array boundaries\n");
		exit(0);
	}
	F.offset = R - F.index;
	return F.f[F.index] + (F.f[F.index + 1] - F.f[F.index]) * F.offset;
}

double GetDifference(Function& F) {
	return (F.f[F.index + 1] - F.f[F.index]);
}

void Update(double delta, Function& F) {
	double tmp = delta * F.offset;
	F.f[F.index + 1] += tmp;
	F.f[F.index] += delta - tmp;
}

void Determinants44() {
	const int nTrainingRecords = 100'000;
	const int nValidationRecords = 20'000;
	const int nMatrixSize = 4;
	const int nFeatures = nMatrixSize * nMatrixSize;
	double min = 0.0;
	double max = 10.0;

	auto features_training = GenerateInput(nTrainingRecords, nFeatures, min, max);
	auto features_validation = GenerateInput(nValidationRecords, nFeatures, min, max);
	auto targets_training = ComputeDeterminantTarget(features_training, nMatrixSize);
	auto targets_validation = ComputeDeterminantTarget(features_validation, nMatrixSize);

	clock_t start_application = clock();
	clock_t current_time = clock();

	double targetMin = *std::min_element(targets_training.begin(), targets_training.end());
	double targetMax = *std::max_element(targets_training.begin(), targets_training.end());

	const int nInner = 70;
	const int nOuter = 1;
	const double alpha = 0.2;
	const int nInnerPoints = 3;
	const int nOuterPoints = 24;
	const double termination = 0.97;

	// Instantiate models
	std::random_device rd;
	std::mt19937 rng(rd());
	std::vector<std::unique_ptr<Function>> innerFunctions;
	for (int i = 0; i < nInner * nFeatures; ++i) {
		auto function = std::make_unique<Function>();
		InitializeFunction(*function, nInnerPoints, min, max, targetMin, targetMax, rng);
		innerFunctions.push_back(std::move(function));
	}
	std::vector<std::unique_ptr<Function>> outerFunctions;
	for (int i = 0; i < nInner; ++i) {
		auto function = std::make_unique<Function>();
		InitializeFunction(*function, nOuterPoints, targetMin, targetMax, targetMin, targetMax, rng);
		outerFunctions.push_back(std::move(function));
	}

	//auxiliary buffers
	std::vector<double> models0(nInner);
	std::vector<double> models1(nOuter);

	std::vector<double> deltas0(nInner);
	std::vector<double> deltas1(nOuter);
	std::vector<double> predictions(nValidationRecords);

	std::vector<double> domain_guard(nInner);

	//training
	printf("Targets are determinants of random 4 * 4 matrices, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < 32; ++epoch) {
		for (int record = 0; record < nTrainingRecords; ++record) {
			for (int k = 0; k < nInner; ++k) {
				models0[k] = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					models0[k] += Compute(features_training[record][j], *innerFunctions[k * nFeatures + j]);
				}
				models0[k] /= nFeatures;

				//we save domain guard for next layer
				if (models0[k] < targetMin) {
					domain_guard[k] = targetMin - models0[k];
					models0[k] = targetMin;
				}
				else if (models0[k] > targetMax) {
					domain_guard[k] = targetMax - models0[k];
					models0[k] = targetMax;
				}
				else {
					domain_guard[k] = 0.0;
				}
			}

			for (int k = 0; k < nOuter; ++k) {
				models1[k] = 0.0;
				for (int j = 0; j < nInner; ++j) {
					models1[k] += Compute(models0[j], *outerFunctions[j]);
				}
				models1[k] /= nInner;
			}

			deltas1[0] = targets_training[record] - models1[0];
			double norm = fabs(deltas1[0]);
			double max = INT_MIN;
			for (int j = 0; j < nInner; ++j) {
				deltas0[j] = deltas1[0] * GetDifference(*outerFunctions[j]);
				double v = fabs(deltas0[j]);
				if (v > max) max = v;
			}
			for (int j = 0; j < nInner; ++j) {
				deltas0[j] = deltas0[j] * norm / max;
			}

			for (int k = 0; k < nOuter; ++k) {
				for (int j = 0; j < nInner; ++j) {
					Update(alpha * deltas1[k], *outerFunctions[j]);
				}
			}

			for (int k = 0; k < nInner; ++k) {
				for (int j = 0; j < nFeatures; ++j) {
					//update must include saved domain guard
					Update(alpha * deltas0[k] + domain_guard[k], *innerFunctions[k * nFeatures + j]);
				}
			}
		}

		//validation
		for (int record = 0; record < nValidationRecords; ++record) {
			for (int k = 0; k < nInner; ++k) {
				models0[k] = 0.0;
				for (int j = 0; j < nFeatures; ++j) {
					models0[k] += Compute(features_validation[record][j], *innerFunctions[k * nFeatures + j]);
				}
				models0[k] /= nFeatures;
				if (models0[k] < targetMin) models0[k] = targetMin;
				if (models0[k] > targetMax) models0[k] = targetMax;
			}
			for (int k = 0; k < nOuter; ++k) {
				models1[k] = 0.0;
				for (int j = 0; j < nInner; ++j) {
					models1[k] += Compute(models0[j], *outerFunctions[j]);
				}
				models1[k] /= nInner;
			}
			predictions[record] = models1[0];
		}
		double pearson = Pearson(predictions, targets_validation);

		current_time = clock();
		printf("%d pearson %4.3f, Time %2.3f\n", epoch, pearson, (double)(current_time - start_application) / CLOCKS_PER_SEC);
		if (pearson >= termination) break;
	}
	printf("\n");
}

int main() {
	Determinants44();
}
