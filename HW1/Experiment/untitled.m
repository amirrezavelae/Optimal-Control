clc
clear

R = 0.1;
tf = 0.01;
u_initial = 0.5;
x0 = [0.05; 0];
max_iter = 100;
N = 1000;

[t_control, t_state, u_opt, x_opt, lambda_opt, grad_history] = GD_algorithm(R, tf, u_initial, x0, max_iter, N);
%% a

figure;
subplot(3,1,1);
stairs(t_control, u_opt, 'r', 'LineWidth',1.5);
title('Optimized Control $u(t)$','Interpreter','latex','FontSize',14);
xlabel('Time (s)','Interpreter','latex','FontSize',12);
ylabel('$u$','Interpreter','latex','FontSize',12);
grid on;

subplot(3,1,2);
plot(t_state, x_opt(:,1), 'b-', 'LineWidth',1.5); hold on;
plot(t_state, x_opt(:,2), 'g--', 'LineWidth',1.5);
title('Trajectory $\mathbf{x}(t)$','Interpreter','latex','FontSize',14);
xlabel('Time (s)','Interpreter','latex','FontSize',12);
ylabel('States','Interpreter','latex','FontSize',12);
legend({'$x_1(t)$','$x_2(t)$'}, 'Interpreter','latex','FontSize',12, 'Location', 'best');
grid on;

subplot(3,1,3);
plot(t_state, lambda_opt(:,1), 'm-', 'LineWidth',1.5); hold on;
plot(t_state, lambda_opt(:,2), 'c--', 'LineWidth',1.5);
title('Costate Trajectory $\mathbf{\lambda}(t)$','Interpreter','latex','FontSize',14);
xlabel('Time (s)','Interpreter','latex','FontSize',12);
ylabel('$\mathbf{\lambda}$','Interpreter','latex','FontSize',12);
legend({'$\lambda_1(t)$','$\lambda_2(t)$'}, 'Interpreter','latex','FontSize',12, 'Location', 'best');
grid on;

%%
num_iters = length(grad_history);
semilogy(1:num_iters, grad_history, 'b-', 'LineWidth', 1.5);

title('Gradient Norm $\|\nabla J(u)\|$ vs. Iteration','Interpreter','latex','FontSize',14);
xlabel('Iteration','Interpreter','latex','FontSize',12);
ylabel('$\|\nabla J(u)\|$','Interpreter','latex','FontSize',12);
grid on;


%% B
clc
R_values = [0.001, 0.01, 0.1, 1];
max_iter = 100;
plot_results_for_R(R_values, tf, u_initial, x0, max_iter, N);

%% C
clc
R = 0.1;
N = 50;
max_iter = 100;
tf_values = [0.5, 2, 5, 10];
plot_results_for_tf(tf_values, R, u_initial, x0, max_iter, N);

%% D
R = 0.1;
tf = 0.78;
x0 = [0.05; 0];
max_iter = 100;
N = 1000;
u_initial_values = [-1, -0.5, 0, 0.5, 1, 1.5];
plot_results_for_u_initial(u_initial_values, R, tf, x0, max_iter, N);

%% E
clc
clear
R = 0.1;
tf = 0.78;
u_initial = 0.5;
x0 = [0.05; 0];
max_iter = 10;
N = 1000;
t_dist = 0.2;
magnitude_dist = 0.3;

[t_control, t_state, u_opt, x_opt, lambda_opt, grad_history] = GD_algorithm_with_disturbance(R, tf, u_initial, x0, max_iter, N, t_dist, magnitude_dist);

plot_optimization_results('u_{initial}$ with disturbance at $t=0.2$ with $mag', 0.3, t_control, u_opt, t_state, x_opt, grad_history)

%% F
clc
clear
R = 0.1;
tf = 0.78;
u_initial = 3;
x0 = [0.05; 0];
max_iter = 100;
N = 200;
t_dist = 0.2;
dist_mag = 0.3;

% prediction horizon length
pred_horizon = 0.5;
% time step size to move the horizon forward
step_size = 0.01;

[t_control_all, t_state_all, u_opt_all, x_opt_all, lambda_opt_all, grad_history_all] = ...
    GD_algorithm_with_disturbance_RHC(R, tf, u_initial, x0, max_iter, N, t_dist, dist_mag, pred_horizon, step_size);
%%
clc
plot_optimization_results("final$ Reciding Horizon with disturbance at $t=0.2$ with $mag", 3, t_control_all, u_opt_all, t_state_all, x_opt_all', grad_history_all);
%%
function [t_control_all, t_state_all, u_opt_all, x_opt_all, lambda_opt_all, grad_history_all] = GD_algorithm_with_disturbance_RHC(R, tf, u_step, x0, max_iter, N, t_dist, dist_mag, pred_horizon, step_size)
    current_time = 0;
    current_state = x0;
    
    % Initialize storage variables
    t_control_all = [];
    t_state_all = [];
    u_opt_all = [];
    x_opt_all = [];
    lambda_opt_all = [];
    grad_history_all = [];
    disturbance_applied = false;
    
    while current_time < tf
        window_start = current_time;
        window_end = min(current_time + pred_horizon, tf);
        window_time = linspace(window_start, window_end, N+1);
        
        u_guess = u_step * ones(N,1);
        
        %GD
        for iter = 1:max_iter
            % Forward integration with current control guess
            [t_state, x] = ode45(@(t, x) dynamics_dist(t, x, u_guess, window_time), window_time, current_state);
            
            % Backward integration of costate dynamics
            p_traj = backward_integration(@(t, p) costate_dynamics(t, p, x, window_time, u_guess), window_time);
            
            % Compute gradient
            delta_u = 2*R*u_guess + p_traj(1:end-1,1) .* (-(x(1:end-1,1) + 0.25));
            grad_norm = sqrt(trapz(window_time(1:end-1), delta_u.^2));
            
            % Store gradient norm
            grad_history_all(end+1) = grad_norm;
            
            if grad_norm < 1e-20
                break;
            end
            alpha = 2;
            u_guess = u_guess - alpha * delta_u;
        end
        u_step = u_guess(1);
        
        % Check and apply disturbance to control
        if ~disturbance_applied && window_start <= t_dist && t_dist < window_start + step_size
            u_step = u_step + dist_mag;
            disturbance_applied = true;
        end
        %plot_optimization_results("Horizon", 1, window_time(1:end-1)', u_guess, t_state, x, grad_history_all)
        u_opt_all(end+1) = u_step;
        t_control_all(end+1) = window_time(1);


        [t_step, x_step] = ode45(@(t, x) dynamics_dist(t, x, u_step, window_time), [window_time(1), window_time(1)+step_size], current_state);

        current_state = x_step(end,:)';
        current_time = current_time + step_size;

        x_opt_all = [x_opt_all, x_step(end,:)'];
        t_state_all(end+1) = t_step(end);
        
        u_initial = u_step;
    end

    function dx = dynamics_dist(t, x, u, t_inp)
        if isscalar(u)
            u = u * ones(size(t_inp(:,1:end-1)));
        end
        dx = dynamics(t, x, u, t_inp);
    end
end


function plot_results_for_u_initial(u_initial_values, R, tf, x0, max_iter, N)
    for i = 1:length(u_initial_values)
        u_initial = u_initial_values(i);
        [t_control, t_state, u_opt, x_opt, ~, grad_history] = GD_algorithm(R, tf, u_initial, x0, max_iter, N);
        plot_optimization_results('u_{initial}', u_initial, t_control, u_opt, t_state, x_opt, grad_history);
    end
end

function plot_results_for_tf(tf_values, R, u_initial, x0, max_iter, N)
    for i = 1:length(tf_values)
        tf = tf_values(i);
        [t_control, t_state, u_opt, x_opt, ~, grad_history] = GD_algorithm(R, tf, u_initial, x0, max_iter, N);
        plot_optimization_results('t_f', tf, t_control, u_opt, t_state, x_opt, grad_history);
    end
end

function plot_results_for_R(R_values, tf, u_initial, x0, max_iter, N)
    for i = 1:length(R_values)
        R = R_values(i);
        [t_control, t_state, u_opt, x_opt, ~, grad_history] = GD_algorithm(R, tf, u_initial, x0, max_iter, N);
        plot_optimization_results('R', R, t_control, u_opt, t_state, x_opt, grad_history);
    end
end

function plot_optimization_results(var, value, t_control, u_opt, t_state, x_opt, grad_history)
    figure;
    
    subplot(3,1,1);
    stairs(t_control, u_opt, 'r', 'LineWidth',1.5);
    title('Optimized Control $u(t)$','Interpreter','latex','FontSize',14);
    xlabel('Time (s)','Interpreter','latex','FontSize',12);
    ylabel('$u$','Interpreter','latex','FontSize',12);
    grid on;
    set(gca, 'FontSize', 12);
    
    subplot(3,1,2);
    plot(t_state, x_opt(:,1), 'b-', 'LineWidth',1.5); hold on;
    plot(t_state, x_opt(:,2), 'g--', 'LineWidth',1.5);
    title('Trajectory $\mathbf{x}(t)$','Interpreter','latex','FontSize',14);
    xlabel('Time (s)','Interpreter','latex','FontSize',12);
    ylabel('States','Interpreter','latex','FontSize',12);
    legend({'$x_1(t)$','$x_2(t)$'}, 'Interpreter','latex','FontSize',12, 'Location', 'best');
    grid on;
    set(gca, 'FontSize', 12);
    
    subplot(3,1,3);
    num_iters = length(grad_history);
    semilogy(1:num_iters, grad_history, 'b-', 'LineWidth',1.5);
    title('Gradient Norm $\|\nabla J(u)\|$ vs. Iteration','Interpreter','latex','FontSize',14);
    xlabel('Iteration','Interpreter','latex','FontSize',12);
    ylabel('$\|\nabla J(u)\|$','Interpreter','latex','FontSize',12);
    grid on;
    set(gca, 'FontSize', 12); % Adjust axis font size
    
    sgtitle([strcat('Results for $', var, ' = ', num2str(value), '$')],'Interpreter','latex','FontSize',16);
    
end

function [t_control, t_state, u_opt, x_opt, lambda_opt, grad_history] = GD_algorithm_with_disturbance(R, tf, u_initial, x0, max_iter, N, t_dist, dist_mag)
    t_inp = linspace(0, tf, N+1);
    alpha = 0.2;
    tolerance = 1e-4;
    u = u_initial * ones(N,1);
    disturbance = dist_mag * double(t_inp >= t_dist);
    % GD loop
    for iter = 1:max_iter
        % Forward integration of state dynamics with disturbance
        [t_state, x] = ode45(@(t,x) dynamics(t, x, u, t_inp), t_inp, x0);
        u = u - disturbance(1:end-1)';
        % Backward integration of costate dynamics
        p = backward_integration(@(t,p) costate_dynamics(t, p, x, t_inp, u), t_inp);
        
        % Compute gradient 
        delta_u = 2*R*u + p(1:end-1,1) .* (-(x(1:end-1,1) + 0.25));
        grad_norm = sqrt(trapz(t_inp(1:end-1), delta_u.^2));
        grad_history(iter) = grad_norm;

        % Update control using gradient descent
        u = u - alpha * delta_u;
        u = u + disturbance(1:end-1)';
        % Check for convergence
        if grad_norm < tolerance
            fprintf('Converged at iteration %d\n', iter);
            break;
        end
    end

    % Assign outputs
    u_opt = u;
    x_opt = x;
    lambda_opt = p;
    t_control = t_inp(1:end-1);
end

function dx = dynamics(t, x, u, t_inp)
    u_interpolated = interp1(t_inp(1:end-1), u, t, 'spline');


    dx1 = -2*(x(1) + 0.25) + (x(2) + 0.5)*exp((25*x(1))/(x(1) + 2)) - (x(1) + 0.25)*u_interpolated;
    dx2 = 0.5 - x(2) - (x(2) + 0.5)*exp((25*x(1))/(x(1) + 2));

    dx = [dx1; dx2];
end

function dp = costate_dynamics(t, p, x, t_inp, u)
    x_interp = interp1(t_inp, x, t);
    u_interpolated = interp1(t_inp(1:end-1), u, t, 'spline');

    dp1 = -2*x_interp(1) + 2*p(1) + p(1)*u_interpolated + (p(2) - p(1)) * (x_interp(2)+0.5) * exp((25*x_interp(1))/(x_interp(1) + 2)) * (50 / (x_interp(1) + 2)^2);
    dp2 = -2*x_interp(2) + p(2) + (p(2) - p(1)) * exp((25*x_interp(1))/(x_interp(1) + 2));

    dp = [dp1; dp2];
end

function p = backward_integration(costatefun, t_inp)
        % Terminal condition for costate
        p_tf = [0; 0];
        
        % Integrate backward in time
        [~, p_rev] = ode45(@(t,p) costatefun(t,p), flip(t_inp), p_tf);
        
        % Reverse the trajectory to match original time order
        p = flip(p_rev,1);
    end

function [t_control, t_state, u_opt, x_opt, lambda_opt, grad_history] = GD_algorithm(R, tf, u_initial, x0, max_iter, N)

    % Initialize parameters
    t_inp = linspace(0, tf, N+1);
    alpha = 0.2;
    tolerance = 1e-4;
    u = u_initial * ones(N,1);

    % GD loop
    for iter = 1:max_iter
        % Forward integration of state dynamics
        [t_state, x] = ode45(@(t,x) dynamics(t, x, u, t_inp), t_inp, x0);
        % Backward integration of costate dynamics
        p = backward_integration(@(t,p) costate_dynamics(t, p, x, t_inp, u), t_inp);
        % Compute gradient 
        delta_u = 2*R*u + p(1:end-1,1) .* (-(x(1:end-1,1) + 0.25));
        grad_norm = sqrt(trapz(t_inp(1:end-1), delta_u.^2));
        grad_history(iter) = grad_norm;

        % Check for convergence
        if grad_norm < tolerance
            fprintf('Converged at iteration %d\n', iter);
            break;
        end
        
        % Update control using gradient descent
        u = u - alpha * delta_u;
    end
    
    % Assign outputs
    u_opt = u;
    x_opt = x;
    lambda_opt = p;
    t_control = t_inp(1:end-1);
end
