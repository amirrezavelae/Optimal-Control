
%% A
clc
clear
R = 0.1; 
t0 = 0;
tf = 0.78; 
N = 100; 
t = linspace(t0, tf, N);


tol = 1e-4;
max_iter = 50;

x_input = zeros(2, N);
p_input = zeros(2, N);
u_input = zeros(1, N);
x0 = [0.05; 0];
x_input(:,1) = x0;
pf = [0, 0];
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)
%% B
x_input = ones(2, N);
p_input = zeros(2, N);
x_input(:,1) = x0;

[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)
%%
x_input = zeros(2, N);
p_input = ones(2, N);
x_input(:,1) = x0;

[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)

%% C
x_input = zeros(2, N);
p_input = zeros(2, N);
x0 = [0; 0];
x_input(:,1) = x0;
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)

%%
x0 = [0; 0.5];
x_input(:,1) = x0;
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)
%%
x0 = [0.1; 0];
x_input(:,1) = x0;
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)

%%
x0 = [0.1; -0.1];
x_input(:,1) = x0;
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)

%% D
x_input = zeros(2, N);
p_input = zeros(2, N);
u_input = zeros(1, N);
x0 = [0.05; 0];
x_input(:,1) = x0;
pf = [0, 0];
[states, costates, control_input, ~] = QuasiLinearization(x_input, p_input, u_input, t, x0, pf, R, tol, max_iter);

plotResults(t, states, costates, control_input)








%%
function plotResults(t, states, costates, control_input)
    figure;
    subplot(3, 1, 1);
    plot(t, states(1,:), 'r', 'LineWidth', 2);
    hold on;
    grid on;
    plot(t, states(2,:), 'b', 'LineWidth', 2);
    xlabel('Time');
    ylabel('State');
    legend('x_1', 'x_2');
    title('State Trajectories');
    subplot(3, 1, 2);
    plot(t, costates(1,:), 'r', 'LineWidth', 2);
    hold on;
    grid on;
    plot(t, costates(2,:), 'b', 'LineWidth', 2);
    xlabel('Time');
    ylabel('Costate');
    legend('p_1', 'p_2');
    title('Costate Trajectories');
    subplot(3, 1, 3);
    plot(t, control_input, 'g', 'LineWidth', 2);
    xlabel('Time');
    ylabel('Control');
    title('Control Trajectory');
    grid on;
end
function [states, costates, control_input, norm_history] = QuasiLinearization(states, costates, control_input, t, initial_state, final_costate, R, tolerance, max_iterations)
    norm_history = [];
    for iter = 1:max_iterations
        prev_state = states;
        prev_costate = costates;

        [A_11, A_12, A_21, A_22, error_state, error_costate] = linearizeSystem(states, costates, R, t);

        %Homogeneous solutions
        homogeneous_solutions = solveHomogeneousSystems(A_11, A_12, A_21, A_22, t);

        %Particular solution
        [particular_state, particular_costate] = solveParticular(A_11, A_12, A_21, A_22, error_state, error_costate, t, initial_state, [0;0]);

        %Update the state and costate guesses
        PH = solveAndCollectHomogeneousCostates(A_11, A_12, A_21, A_22, t);
        control_coefficients = PH \ (final_costate - particular_costate(:,end));
        [states, costates] = updateGuesses(particular_state, particular_costate, homogeneous_solutions, control_coefficients);

        %Compute the new control guess
        control_input = computeControl(states, costates, R);

        %Calculate the norm
        diff_norm = max([max(abs(states(:) - prev_state(:))), max(abs(costates(:) - prev_costate(:)))]);
        norm_history = [norm_history; diff_norm];

        if diff_norm < tolerance
            break;
        end
    end
end
function homogeneous_solutions = solveHomogeneousSystems(A11, A12, A21, A22, t)
    homogeneous_solutions = cell(2,1);
    identity_matrix = eye(2);
    for hh = 1:2
        [xH, pH] = solveHomogeneous(A11, A12, A21, A22, t, [0; 0], identity_matrix(:, hh));
        homogeneous_solutions{hh} = {xH, pH};
    end
end
function PH = solveAndCollectHomogeneousCostates(A11, A12, A21, A22, t)
    identity_matrix = eye(2);
    PH = [];
    for hh = 1:2
        [~, pH] = solveHomogeneous(A11, A12, A21, A22, t, [0; 0], identity_matrix(:, hh));
        PH = [PH, pH(:, end)];
    end
end
function [updated_state, updated_costate] = updateGuesses(particular_state, particular_costate, homogeneous_solutions, control_coefficients)
    updated_state = particular_state;
    updated_costate = particular_costate;
    for hh = 1:2
        updated_state = updated_state + control_coefficients(hh) * homogeneous_solutions{hh}{1};
        updated_costate = updated_costate + control_coefficients(hh) * homogeneous_solutions{hh}{2};
    end
end
function control_input = computeControl(states, costates, R)
    control_input = (1 / (2 * R)) * (costates(1, :)) .* (states(1, :) + 0.25);
end
function [A11, A12, A21, A22, e1, e2] = linearizeSystem(x, p, R, t)
    N = length(t);
    eps = 1e-6;
    
    %Compute Jacobian matrices
    [A11, A12, A21, A22] = computeJacobian(x, p, R, N, eps);

    for k = 1:N
        X = x(:, k);
        P = p(:, k);
        [xp, dp] = reducedSystem(X, P, R);
        
        A = [A11(:,:,k), A12(:,:,k); A21(:,:,k), A22(:,:,k)];
        XP = [X; P];

        %Calculate the residual
        E = [xp; dp] - A * XP;
        
        e1(:, k) = E(1:2);
        e2(:, k) = E(3:4);
    end
end
function [A11, A12, A21, A22] = computeJacobian(x, p, R, N, eps)
    %MATLAB VELAM NAKARD!!!!
    A11 = zeros(2, 2, N);
    A12 = zeros(2, 2, N);
    A21 = zeros(2, 2, N);
    A22 = zeros(2, 2, N);

    %Loop through each time step
    for k = 1:N
        X = x(:, k);
        P = p(:, k);
        [xp, dp] = reducedSystem(X, P, R);
        for i = 1:2
            %Perturb X
            X_perturbed = X;
            X_perturbed(i) = X_perturbed(i) + eps;
            [xdot_perturbed, pdot_perturbed] = reducedSystem(X_perturbed, P, R);

            A11(:, i, k) = (xdot_perturbed - xp) / eps;
            A21(:, i, k) = (pdot_perturbed - dp) / eps;
        end

        for i = 1:2
            %Perturb P
            P_perturbed = P;
            P_perturbed(i) = P_perturbed(i) + eps;
            [xdot_perturbed, pdot_perturbed] = reducedSystem(X, P_perturbed, R);
            A12(:, i, k) = (xdot_perturbed - xp) / eps;
            A22(:, i, k) = (pdot_perturbed - dp) / eps;
        end
    end
end
function [xH,pH] = solveHomogeneous(A11,A12,A21,A22,t,xH0,pH0)
    XP0 = [xH0; pH0];
    odeFun = @(t_inp,XP) homogeneousSystem(t_inp,XP,A11,A12,A21,A22,t);
    [~,XP_sol] = ode45(odeFun, t, XP0);
    xH = XP_sol(:,1:2)';
    pH = XP_sol(:,3:4)';
end
function dXP = homogeneousSystem(t_inp,XP,A11,A12,A21,A22,t)
    x = XP(1:2); 
    p = XP(3:4);
    A = inpA(A11, A12, A21, A22, t_inp, t);
    dXP = A*[x; p];
end
function [xP,pP] = solveParticular(A11,A12,A21,A22,e1,e2,t,x0,p0)
    XP0 = [x0; p0];
    odeFun = @(t_inp,XP) particularSystem(t_inp,XP,A11,A12,A21,A22,e1,e2,t);
    [~,XP_sol] = ode45(odeFun, t, XP0);
    xP = XP_sol(:,1:2)';
    pP = XP_sol(:,3:4)';
end
function dXP = particularSystem(t_inp,XP,A11,A12,A21,A22,e1,e2,t)
    x=XP(1:2); p=XP(3:4);
    A = inpA(A11, A12, A21, A22, t_inp, t);
    E = inpE(e1, e2, t_inp, t);
    dXP = A*[x; p] + E;
end
function E = inpE(e1, e2, t_inp, t)
    e1_t = inpVector(e1,t_inp,t);
    e2_t = inpVector(e2,t_inp,t);
    E = [e1_t; e2_t];
end
function A_t = inpA(A11, A12, A21, A22, t_inp, t)
    A11_t = inpMatrix(A11, t_inp, t);
    A12_t = inpMatrix(A12, t_inp, t);
    A21_t = inpMatrix(A21, t_inp, t);
    A22_t = inpMatrix(A22, t_inp, t);
    
    A_t = [A11_t, A12_t; A21_t, A22_t];
end
function A_t = inpMatrix(A, t_inp, t)
    for i=1:2
        for j=1:2
        A_ij = squeeze(A(i,j,:));
        A_t(i,j) = interp1(t,A_ij,t_inp,'spline');
        end
    end
end
function v_t = inpVector(v,t_inp,t)

    v_t = interp1(t,v',t_inp,'spline')';
end
function dx = stateDynamics(x,u_interpolated)
    dx1 = -2*(x(1) + 0.25) + (x(2) + 0.5)*exp((25*x(1))/(x(1) + 2)) - (x(1) + 0.25)*u_interpolated;
    dx2 = 0.5 - x(2) - (x(2) + 0.5)*exp((25*x(1))/(x(1) + 2));
    dx = [dx1; dx2];
end
function dp = costateDynamics(x,p,u)
    dp1 = -2*x(1) + 2*p(1) + p(1)*u + (p(2) - p(1)) * (x(2)+0.5) * exp((25*x(1))/(x(1) + 2)) * (50 / (x(1) + 2)^2);
    dp2 = -2*x(2) + p(2) + (p(2) - p(1)) * exp((25*x(1))/(x(1) + 2));
    dp = [dp1; dp2];
end
function [xp,dp] = reducedSystem(X,P,R)
    u = (1/(2*R))*P(1)*(X(1)+0.25);
    %xp = stateDynamics(X,u);
    xp = dynamics_uncertain(X,u);
    dp = costateDynamics(X,P,u);
end

function dx = dynamics_uncertain(x, u)
    dx1 = -1*(x(1) + 0.2) + (x(2) + 0.5)*exp(x(1)/(x(1) + 2)) - (x(1) + 0.25)*u;
    dx2 = 0.2 - x(2) - (x(2) + 0.5)*exp(x(1)/(x(1) + 2));
    dx = [dx1; dx2];
end
