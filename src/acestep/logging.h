#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#ifndef ACESTEP_LOG_LEVEL
#  if defined(ACESTEP_ENABLE_VERBOSE_LOGGING) && ACESTEP_ENABLE_VERBOSE_LOGGING
#    define ACESTEP_LOG_LEVEL 4
#  elif defined(ACESTEP_ENABLE_LOGGING) && ACESTEP_ENABLE_LOGGING
#    define ACESTEP_LOG_LEVEL 2
#  else
#    define ACESTEP_LOG_LEVEL 0
#  endif
#endif

#ifndef ACESTEP_DEBUG_DUMPS_ENABLED
#  if defined(ACESTEP_ENABLE_DEBUG_DUMPS) && ACESTEP_ENABLE_DEBUG_DUMPS
#    define ACESTEP_DEBUG_DUMPS_ENABLED 1
#  else
#    define ACESTEP_DEBUG_DUMPS_ENABLED 0
#  endif
#endif

namespace acestep {

inline void log_message(int level, const char * tag, const char * fmt, ...) {
#if ACESTEP_LOG_LEVEL > 0
    if (level > ACESTEP_LOG_LEVEL) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "[acestep:%s] ", tag);
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
    va_end(args);
#else
    (void) level;
    (void) tag;
    (void) fmt;
#endif
}

} // namespace acestep

#define ACESTEP_LOG_ERROR(...)   ::acestep::log_message(1, "error", __VA_ARGS__)
#define ACESTEP_LOG_WARN(...)    ::acestep::log_message(2, "warn", __VA_ARGS__)
#define ACESTEP_LOG_INFO(...)    ::acestep::log_message(3, "info", __VA_ARGS__)
#define ACESTEP_LOG_DEBUG(...)   ::acestep::log_message(4, "debug", __VA_ARGS__)
#define ACESTEP_LOG_TRACE(...)   ::acestep::log_message(5, "trace", __VA_ARGS__)

#if ACESTEP_DEBUG_DUMPS_ENABLED
#  define ACESTEP_DEBUG_DUMP_ENABLED() 1
#else
#  define ACESTEP_DEBUG_DUMP_ENABLED() 0
#endif
