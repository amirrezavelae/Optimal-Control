clc
clear
close all
A = [0.8 0.1; -0.1 1.2];
B = [0.005; 0.05];
Q = [0.25 0; 0 0.05];
R = 0.05;

% Solve for the optimal gain matrix K using LQR
[K, P] = lqr(A, B, Q, R);

disp('Optimal Feedback Gain K:');
disp(K);

disp('Optimal Cost-to-Go matrix P:');
disp(P);


%% Value Iteration Implementation

clc
exploration_interval = 5;
batch_size = 20;
total_steps = 300;
gamma = 0.99;

% Initialize storage
gain_history = zeros(total_steps+1, 2);
state_action_history = zeros(3, total_steps+1);
state_history = zeros(2, total_steps+1);
H_history = zeros(3, 3, total_steps+1);

current_H = zeros(3,3);
gain_history(1,:) = [20, 12];
state_history(:,1) = 10*rand(2,1);
state_action_history(1:2,1) = state_history(:,1);
state_action_history(3,1) = -gain_history(1,:)*state_action_history(1:2,1);

for step = 1:total_steps
    % 1. System Propagation with Exploration
    if mod(step, exploration_interval+1) == 0
        % Exploration phase
        state_action_history(3,step-exploration_interval) = ...
            state_action_history(3,step-exploration_interval) + 0.01*randn();
        state_history(:,step+1) = 10*rand(2,1);
        state_action_history(1:2,step+1) = state_history(:,step+1);
        state_action_history(3,step+1) = -gain_history(step,:)*state_action_history(1:2,step+1);
    else
        % Normal operation
        state_history(:,step+1) = A*state_history(:,step) + ...
            B*(state_action_history(3,step) + 0.01*randn());
        state_action_history(1:2,step+1) = state_history(:,step+1);
        state_action_history(3,step+1) = -gain_history(step,:)*state_action_history(1:2,step+1);
    end

    % 2. Batch Parameter Update
    if mod(step, batch_size) == 0
        [H_updated, new_gains] = valueIterationUpdate(...
            state_action_history(:,1:step+1), ...
            Q, R, gamma, current_H, batch_size);
        
        % Store updated parameters
        current_H = H_updated;
        H_history(:,:,step+1) = current_H;
        gain_history(step+1,:) = new_gains;
    else
        % Carry previous values forward
        H_history(:,:,step+1) = current_H;
        gain_history(step+1,:) = gain_history(step,:);
    end
end


figure;
plot(1:total_steps, gain_history(1:total_steps,1), 'b', ...
     1:total_steps, gain_history(1:total_steps,2), 'r');
hold on;
plot([1 total_steps], [K_opt(1) K_opt(1)], 'b--', ...
     [1 total_steps], [K_opt(2) K_opt(2)], 'r--');
xlabel('Iteration');
ylabel('Control Gains');
title('Value Iteration Convergence');
legend('K_1', 'K_2', 'Optimal K_1', 'Optimal K_2');
grid on;






%%

function new_gains = computeNewGains(H)
    % Computes new controller gains from parameter matrix H
    % using optimal control law: u = -Kx = -(H_uu^-1 H_ux)x

    H33 = max(H(3,3), 1e-6);
    H13 = H(1,3);
    H23 = H(2,3);

    new_gains = [H13/H33, H23/H33];
end

function [H_new, K_new] = valueIterationUpdate(z_history, Q, R, gamma, H_current, batch_size)
    % Extract recent experiences
    
    start_idx = size(z_history,2) - batch_size;
    C = zeros(batch_size, 6);
    y = zeros(batch_size, 1);

    [H_xx, H_xu, H_uu] = decomposeH(H_current);
    P = H_xx - H_xu*(H_uu\H_xu'); 
    
    % Build least squares problem
    for i = 1:batch_size -1
        z = z_history(:,start_idx+i);
        z_next = z_history(:,start_idx+i+1);

        x = z(1:2);
        u = z(3);
        x_next = z_next(1:2);

        immediate_cost = x'*Q*x + u'*R*u;
        future_value = x_next'*P*x_next;
        y(i) = immediate_cost + gamma*future_value;

        C(i,:) = [x(1)^2, x(2)^2, u^2, ...
                  2*x(1)*x(2), ...
                  2*x(1)*u, ...
                  2*x(2)*u];
    end
    
    % Solve least squares problem
    theta = C \ y;
    
    % Rebuild H matrix
    H_new = [theta(1), theta(4), theta(5);
             theta(4), theta(2), theta(6);
             theta(5), theta(6), theta(3)];
    
    % Compute new gains
    K_new = computeNewGains(H_new);
end

function [H_xx, H_xu, H_uu] = decomposeH(H)
    % Decompose H matrix into subcomponents
    H_xx = H(1:2,1:2);
    H_xu = H(1:2,3);
    H_uu = H(3,3);
end

