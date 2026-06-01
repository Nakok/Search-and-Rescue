# ── sar_lte_daemon Makefile ──────────────────────────────────────────────────
# Builds the ns-3.41 LTE link-quality daemon from Ubuntu 24.04's apt packages.
#
# Dependencies (install once per node):
#   sudo apt install -y libns3-dev nlohmann-json3-dev
#
# Usage:
#   make            — build ./build/sar_lte_daemon
#   make install    — copy binary to /usr/local/bin/
#   make clean      — remove build/
# ─────────────────────────────────────────────────────────────────────────────

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
            -Wno-deprecated-declarations

# ── ns-3 via pkg-config (Ubuntu 24.04 has ns3-*.pc files) ───────────────────
NS3_MODULES := ns3-core ns3-network ns3-internet ns3-mobility ns3-lte \
			   ns3-point-to-point ns3-applications ns3-flow-monitor

NS3_CFLAGS  := $(shell pkg-config --cflags $(NS3_MODULES) 2>/dev/null || echo "-I/usr/include/ns3")
NS3_LDFLAGS := $(shell pkg-config --libs   $(NS3_MODULES) 2>/dev/null || \
		   echo "-lns3-core -lns3-network -lns3-internet -lns3-mobility \
			   -lns3-lte -lns3-point-to-point -lns3-applications \
			   -lns3-flow-monitor -lns3-stats -lgsl -lgslcblas \
			   -lsqlite3 -lxml2")

# ── nlohmann/json (header-only) ───────────────────────────────────────────────
JSON_INC := /usr/include

# ── Combine ───────────────────────────────────────────────────────────────────
INCLUDES := $(NS3_CFLAGS) -I$(JSON_INC)
LDFLAGS  := $(NS3_LDFLAGS) -lpthread -ldl

TARGET   := build/sar_lte_daemon
SRC      := sar_lte_daemon.cc

.PHONY: all install clean check-deps

all: check-deps $(TARGET)

check-deps:
	@pkg-config --exists ns3-core 2>/dev/null || test -d /usr/include/ns3 || { \
	  echo ""; \
	  echo "ERROR: ns-3 headers not found."; \
	  echo "Install with:  sudo apt install -y libns3-dev nlohmann-json3-dev"; \
	  echo ""; \
	  exit 1; }
	@test -f $(JSON_INC)/nlohmann/json.hpp || { \
	  echo ""; \
	  echo "ERROR: nlohmann/json.hpp not found at $(JSON_INC)/nlohmann/json.hpp"; \
	  echo "Install with:  sudo apt install -y nlohmann-json3-dev"; \
	  echo ""; \
	  exit 1; }

$(TARGET): $(SRC)
	@mkdir -p build
	@echo "[make] Building $(TARGET)"
	$(CXX) $(CXXFLAGS) $(INCLUDES) -o $@ $< $(LDFLAGS)
	@echo "[make] OK — $(TARGET)"

install: $(TARGET)
	install -m 755 $(TARGET) /usr/local/bin/sar_lte_daemon
	@echo "[make] Installed to /usr/local/bin/sar_lte_daemon"

clean:
	rm -rf build/

