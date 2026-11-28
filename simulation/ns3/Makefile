# p2_lte: paper 2's rural LTE network in ns-3 LENA (ns-3.41 from Ubuntu 24.04's libns3-dev; nlohmann-json3-dev).
#   make            build build/p2_lte
#   make clean
CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -Wno-deprecated-declarations
MODULES  := ns3-core ns3-network ns3-internet ns3-mobility ns3-lte ns3-point-to-point ns3-applications ns3-propagation ns3-spectrum
CFLAGS_NS3 := $(shell pkg-config --cflags $(MODULES) 2>/dev/null || echo -I/usr/include/ns3)
LIBS_NS3   := $(shell pkg-config --libs $(MODULES) 2>/dev/null || echo -lns3-core -lns3-network -lns3-internet -lns3-mobility -lns3-lte -lns3-point-to-point -lns3-applications -lns3-propagation -lns3-spectrum)

build/p2_lte: p2_lte.cc
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(CFLAGS_NS3) -o $@ $< $(LIBS_NS3) -lpthread

.PHONY: clean all
all: build/p2_lte build/v7_lte
clean:
	rm -rf build

# v7: the realistic network (docs/paper3_v7_plan.md)
build/v7_lte: v7_lte.cc
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(CFLAGS_NS3) -o $@ $< $(LIBS_NS3) -lpthread
