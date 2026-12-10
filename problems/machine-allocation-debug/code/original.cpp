// job_allocator.cpp
//
// Assign every job to a machine. A machine can run only one job at a time.
// Use as few machines as possible. Print the machine of every job and the
// total number of machines.
//
// A job occupies the time interval [start, start + duration): a machine that
// becomes free at time t can take a job that starts at time t.
//
// Example: jobs (start, duration) = (0, 5), (2, 5), (5, 3)
//   job 0 -> machine 0, job 1 -> machine 1, job 2 -> machine 0
//   total machines: 2
//
// The program below does not work. Fix it, and add your own test cases.

#include <cstdint>
#include <iostream>
#include <set>
#include <vector>

using Time = std::int64_t;

class Job {
public:
    Job(int id, Time start, Time duration)
        : id_(id), start_(start), duration_(duration) {}

    int id() const { return id_; }
    Time start() const { return start_; }
    Time duration() const { return duration_; }
    Time end() const { return start_ + duration_; }

private:
    int id_;
    Time start_;
    Time duration_;
};

struct Machine {
    int id;
};

struct MachineState {
    Time next_free_time;
    Machine machine;
};

struct Assignment {
    int job_id;
    int machine_id;
};

struct AllocationResult {
    std::vector<Assignment> assignments;
    int machine_count;
};

class MachinePool {
public:
    Machine create_machine() { return Machine{next_id_++}; }

private:
    int next_id_ = 0;
};

AllocationResult allocate(const std::vector<Job>& jobs) {
    MachinePool pool;
    std::set<MachineState> states;
    AllocationResult result;
    result.machine_count = 0;

    for (const Job& job : jobs) {
        auto it = states.begin();
        const MachineState& next_free_machine = *it;

        Machine machine;
        if (next_free_machine.next_free_time > job.start()) {
            machine = pool.create_machine();
        } else {
            machine = next_free_machine.machine;
        }

        states.insert(MachineState{job.end(), machine});
        result.assignments.push_back(Assignment{job.id(), machine.id});
    }

    return result;
}

void print_result(const AllocationResult& result) {
    for (const Assignment& a : result.assignments) {
        std::cout << "Job " << a.job_id << " -> Machine " << a.machine_id << '\n';
    }
    std::cout << "Total machines: " << result.machine_count << '\n';
}

int main() {
    std::vector<Job> jobs = {
        Job(0, 0, 5),
        Job(1, 2, 5),
        Job(2, 5, 3),
    };

    AllocationResult result = allocate(jobs);
    print_result(result);
    return 0;
}
