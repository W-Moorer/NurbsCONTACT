#pragma once
#include <stdexcept>
#include <string_view>
#ifdef __linux__
#include <sys/utsname.h>
#endif

inline void require_comparison_server() {
#ifdef __linux__
    utsname host{};
    if (uname(&host) == 0 && std::string_view(host.nodename) == "1110server2" &&
        std::string_view(host.release).find("microsoft") == std::string_view::npos)
        return;
#endif
    throw std::runtime_error("Run this robot benchmark on 1110-server2.");
}
