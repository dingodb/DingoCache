// The build gives every unit test the environment set in
// test/support/unit_test_defaults.cc (CMakeLists.txt): a test that builds a
// store from the environment depends on it.

#include <gtest/gtest.h>

#include <cstdlib>
#include <string>

namespace {
std::string Env(const char* name) {
  const char* value = std::getenv(name);
  return value ? value : "<unset>";
}
}  // namespace

TEST(UnitTestEnvironment, EveryItemOfTheTestEnvironmentIsSet) {
  EXPECT_EQ(Env("DFKV_SLAB_WRITE"), "buffered");
}
