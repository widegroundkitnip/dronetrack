#pragma once

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace edge_io {

// Only stdout is piped. Diagnostics go directly to the caller's stderr.
class ChildOutput {
public:
    explicit ChildOutput(std::vector<std::string> args) : name_(args.at(0)) {
        std::vector<char*> argv;
        for (auto& arg : args) argv.push_back(arg.data());
        argv.push_back(nullptr);

        int pipe_fds[2];
        if (pipe2(pipe_fds, O_CLOEXEC) < 0) {
            throw std::system_error(errno, std::generic_category(), "pipe");
        }
        posix_spawn_file_actions_t actions;
        int error = posix_spawn_file_actions_init(&actions);
        if (!error) {
            error = posix_spawn_file_actions_adddup2(&actions, pipe_fds[1], STDOUT_FILENO);
            if (!error) {
                error = posix_spawnp(&pid_, argv[0], &actions, nullptr, argv.data(), environ);
            }
            posix_spawn_file_actions_destroy(&actions);
        }
        close(pipe_fds[1]);
        if (error) {
            close(pipe_fds[0]);
            throw std::system_error(error, std::generic_category(), name_);
        }
        fd_ = pipe_fds[0];
    }

    ChildOutput(const ChildOutput&) = delete;
    ChildOutput& operator=(const ChildOutput&) = delete;

    ~ChildOutput() {
        if (pid_ > 0) {
            // Processing stopped before EOF, for example on a malformed header.
            kill(pid_, SIGKILL);
            int status;
            wait(status);
        }
        close(fd_);
    }

    // Fill one buffer across short reads. EOF is valid only after a clean exit.
    size_t read(void* buffer, size_t size) {
        size_t used = 0;
        while (used < size) {
            const ssize_t n = ::read(fd_, static_cast<char*>(buffer) + used, size - used);
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::system_error(errno, std::generic_category(), name_);
            }
            if (n == 0) {
                int status;
                if (!wait(status) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
                    throw std::runtime_error(name_ + " failed");
                }
                break;
            }
            used += static_cast<size_t>(n);
        }
        return used;
    }

private:
    bool wait(int& status) noexcept {
        pid_t result;
        do {
            result = waitpid(pid_, &status, 0);
        } while (result < 0 && errno == EINTR);
        pid_ = -1;
        return result > 0;
    }

    std::string name_;
    int fd_ = -1;
    pid_t pid_ = -1;
};

inline void check_report(const std::filesystem::path& path,
                         const std::vector<std::filesystem::path>& inputs) {
    namespace fs = std::filesystem;
    const auto status = fs::symlink_status(path);
    if (!fs::exists(status)) return;
    if (!fs::is_regular_file(status)) {
        throw std::runtime_error("Report destination must be a regular file, not a directory or link");
    }
    for (const auto& input : inputs) {
        if (!input.empty() && fs::exists(input) && fs::equivalent(path, input)) {
            throw std::runtime_error("Report cannot replace an input file");
        }
    }
}

inline void write_report(const std::filesystem::path& path,
                         const std::vector<std::filesystem::path>& inputs, std::string_view json) {
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    check_report(path, inputs);

    // Same-directory rename keeps an earlier report intact even if close fails.
    std::string temp = (path.parent_path() / ".dronetrack-XXXXXX").string();
    const int fd = mkstemp(temp.data());
    if (fd < 0) throw std::system_error(errno, std::generic_category(), "Create report");
    while (!json.empty()) {
        const ssize_t n = write(fd, json.data(), json.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        json.remove_prefix(static_cast<size_t>(n));
    }
    if (close(fd) != 0 || !json.empty() || std::rename(temp.c_str(), path.c_str()) != 0) {
        std::remove(temp.c_str());
        throw std::runtime_error("Could not finish JSON report: " + path.string());
    }
}

}  // namespace edge_io
