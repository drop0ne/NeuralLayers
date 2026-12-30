#include "neurallayers.hpp"
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

using namespace neurallayers;
#define REQUIRE(expr) do { if (!(expr)) { \
    std::cerr << "C++ failed at line " << __LINE__ << " " << #expr << '\n'; \
    std::exit(EXIT_FAILURE); } } while (false)

template<typename Error = std::invalid_argument, typename Test>
void rejects(Test test) {
    try { test(); }
    catch (const Error&) { return; }
    REQUIRE(false);
}

static void unit() {
    Matrix x{1,2,{1000,-1000}}, z{1,1,{0}};
    const auto correct = softmax_cross_entropy(x,{0});
    REQUIRE(correct.loss == 0 && correct.dlogits.data[0] == 0);
    const auto wrong = softmax_cross_entropy(x,{1});
    REQUIRE(wrong.loss == 2000 && wrong.dlogits.data[0] == 1 && wrong.dlogits.data[1] == -1);
    const auto rare = softmax_cross_entropy({1,2,{40,0}}, {0});
    REQUIRE(rare.loss > 0 && rare.loss < 1e-16 && rare.dlogits.data[0] < 0);
    REQUIRE(softmax_cross_entropy(z,{0}).loss == 0);
    auto sig = activate(x,Activation::sigmoid);
    REQUIRE(sig.data[0] == 1 && sig.data[1] == 0);
    REQUIRE(activate_backward(z,{1,1,{1}},Activation::relu).data[0] == 0);
    rejects([&] { softmax_cross_entropy(x,{2}); });
    rejects([&] { softmax_cross_entropy(x,{0,1}); });
    rejects([&] { activate(x,static_cast<Activation>(9)); });
    rejects([&] { activate_backward(x,z,Activation::tanh); });
    rejects([&] { dense(x,x,z); });
    rejects([&] { dense_backward(x,x,z); });
    rejects([&] { embedding(x,{0,1}); });
    rejects([&] { embedding_backward(1,{1},z); });
    rejects([] { activate({0,2,{}},Activation::relu); });
    rejects([] { activate({1,2,{1}},Activation::relu); });
    rejects([] { activate({std::numeric_limits<size_t>::max(),2,{1}},Activation::relu); });
    rejects([] { activate({1,1,{NAN}},Activation::relu); });
    Matrix big{256,256,std::vector<double>(max_elements)};
    REQUIRE(activate(big,Activation::sigmoid).data.size() == max_elements);
    rejects([&] { dense(big,big,{1,256,std::vector<double>(256)}); });
    const double high = std::numeric_limits<double>::max();
    rejects<std::overflow_error>([&] { softmax_cross_entropy({1,2,{high,-high}}, {1}); });
    rejects<std::overflow_error>([&] { dense({1,1,{high}},{1,1,{2}},z); });
    rejects<std::overflow_error>([&] { embedding_backward(1,{0,0},{2,1,{high,high}}); });
}

static void print_matrix(const Matrix& x) {
    for (double v : x.data) std::cout << ' ' << v;
}

static double run(const Matrix& x, const Matrix& w, const Matrix& b, bool emit) {
    auto y = dense(x,w,b);
    auto ce = softmax_cross_entropy(y,{0,1});
    auto g = dense_backward(x,w,ce.dlogits);
    if (!emit) return ce.loss + g.dw.data[0];
    print_matrix(y); std::cout << ' ' << ce.loss;
    print_matrix(ce.dlogits); print_matrix(g.dx); print_matrix(g.dw); print_matrix(g.db);
    for (auto kind : {Activation::relu,Activation::tanh,Activation::sigmoid}) {
        print_matrix(activate(x,kind));
        print_matrix(activate_backward(x,x,kind));
    }
    print_matrix(embedding(w,{2,0,2}));
    print_matrix(embedding_backward(3,{2,0,2},w));
    std::cout << '\n';
    return ce.loss;
}

int main(int argc, char** argv) {
    Matrix x{2,3,{1,2,3,4,5,6}}, w{3,2,{0.5,-0.5,-1,1,0.5,-0.5}}, b{1,2,{0,0}};
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        auto start = std::clock();
        double sum = 0;
        for (size_t i = 0; i < 10000; ++i) sum += run(x,w,b,false);
        REQUIRE(std::abs(sum-10000*(std::log(2)+0.75)) < 1e-6);
        std::cout << "C++ 10000 dense/loss/backward "
                  << static_cast<double>(std::clock()-start)/CLOCKS_PER_SEC
                  << " CPU seconds checksum " << std::setprecision(10) << sum << '\n';
        return 0;
    }
    unit();
    std::cout << std::setprecision(17);
    while (std::cin >> x.data[0]) {
        for (size_t i = 1; i < x.data.size(); ++i) REQUIRE(std::cin >> x.data[i]);
        for (double& u : w.data) REQUIRE(std::cin >> u);
        for (double& u : b.data) REQUIRE(std::cin >> u);
        run(x,w,b,true);
    }
    return std::cin.eof() ? 0 : 1;
}
