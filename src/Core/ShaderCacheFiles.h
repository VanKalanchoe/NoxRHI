#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// The shader cache's files on disk: <cache>/<source>/<source>.<stage>.<entry point>.<source hash><.bin | .spv | .dxil.bin | .nrmtl>. A changed
// source gets a new hash and so new files; without a prune the old ones stayed for good (30 000 files, 4 GB, in a month of work).
namespace NRI::ShaderCacheFiles
{
    // A file was loaded: its write time says when it was last used (at most one touch a day; the time is of no other use, the name holds the hash).
    inline void MarkUsed(const std::filesystem::path& path)
    {
        std::error_code error;
        const auto now = std::filesystem::file_time_type::clock::now();
        const auto written = std::filesystem::last_write_time(path, error);
        if (!error && now - written > std::chrono::hours(24))
            std::filesystem::last_write_time(path, now, error);
    }

    // "<source>.<stage>.<entry point>" and the hash of a cache file's name; false: not one of them (left alone).
    inline bool ParseName(const std::string& name, std::string& stage, std::string& hash)
    {
        size_t end = std::string::npos;
        for (const char* extension : { ".dxil.bin", ".bin", ".spv", ".nrmtl" })
            if (name.ends_with(extension))
            {
                end = name.size() - std::char_traits<char>::length(extension);
                break;
            }
        if (end == std::string::npos)
            return false;
        const size_t dot = name.rfind('.', end - 1);
        if (end == 0 || dot == std::string::npos || dot == 0 || dot + 1 >= end)
            return false;
        hash = name.substr(dot + 1, end - dot - 1);
        if (!std::all_of(hash.begin(), hash.end(), [](char c) { return c >= '0' && c <= '9'; }))
            return false;
        stage = name.substr(0, dot);
        return true;
    }

    struct PruneResult
    {
        uint32_t Files = 0;
        uint64_t Bytes = 0;
    };

    // Deletes the versions of each stage not used for `unusedFor`, but never its `keep` most recently used ones (after a long break the
    // shaders in use are still there). A version's files (binary, SPIR-V, DXIL) stay or go together.
    inline PruneResult Prune(const std::filesystem::path& cache, std::chrono::hours unusedFor, size_t keep)
    {
        namespace fs = std::filesystem;
        struct Version
        {
            fs::file_time_type Used = fs::file_time_type::min();
            std::vector<std::pair<fs::path, uint64_t>> Files;
        };
        PruneResult result;
        std::error_code error;
        const auto limit = fs::file_time_type::clock::now() - unusedFor;
        for (fs::directory_iterator folder(cache, error), end; !error && folder != end; folder.increment(error))
        {
            std::error_code folderError;
            if (!folder->is_directory(folderError) || folder->is_symlink(folderError))
                continue;
            std::map<std::string, std::map<std::string, Version>> stages;
            for (fs::directory_iterator file(folder->path(), folderError); !folderError && file != end; file.increment(folderError))
            {
                std::error_code fileError;
                std::string stage, hash;
                if (!file->is_regular_file(fileError) || !ParseName(file->path().filename().string(), stage, hash))
                    continue;
                const auto written = file->last_write_time(fileError);
                if (fileError)
                    continue;
                const uint64_t size = file->file_size(fileError);
                Version& version = stages[stage][hash];
                version.Used = std::max(version.Used, written);
                version.Files.emplace_back(file->path(), fileError ? 0 : size);
            }
            for (auto& [stage, versions] : stages)
            {
                std::vector<const Version*> newest;
                for (const auto& [hash, version] : versions)
                    newest.push_back(&version);
                std::sort(newest.begin(), newest.end(), [](const Version* a, const Version* b) { return a->Used > b->Used; });
                for (size_t i = keep; i < newest.size(); ++i)
                    if (newest[i]->Used < limit)
                        for (const auto& [path, size] : newest[i]->Files)
                        {
                            std::error_code removeError;
                            if (fs::remove(path, removeError)) // (one another program has open stays)
                            {
                                ++result.Files;
                                result.Bytes += size;
                            }
                        }
            }
        }
        return result;
    }
}
