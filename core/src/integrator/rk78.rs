use crate::{
    dynamics::Dynamics,
    integrator::{
        IntegrationError, RKStep, RungeKuttaSettings, STAGES, Solution, SolutionMetadata,
        tableau::{BUTCHER_A, BUTCHER_B7, BUTCHER_B8, BUTCHER_C},
    },
    state_models::ODEState,
};

const ERROR_EXPONENT: f64 = 1.0 / 8.0;

pub fn rk_step<D: Dynamics>(
    dynamics_model: &D,
    t: f64,
    initial_state: D::State,
    step_size: f64,
) -> RKStep<D::State> {
    let mut slope_map = [<D::State as ODEState>::zero(); STAGES];

    for i in 0..STAGES {
        let mut stage_state = initial_state;
        for j in 0..i {
            if BUTCHER_A[i][j] != 0.0 {
                stage_state = stage_state + slope_map[j] * (step_size * BUTCHER_A[i][j]);
            }
        }
        slope_map[i] = dynamics_model.derivative(t + BUTCHER_C[i] * step_size, &stage_state);
    }
    let y7 = (0..STAGES).fold(initial_state, |acc, i| {
        acc + slope_map[i] * (step_size * BUTCHER_B7[i])
    });
    let y8 = (0..STAGES).fold(initial_state, |acc, i| {
        acc + slope_map[i] * (step_size * BUTCHER_B8[i])
    });
    RKStep { y7, y8 }
}

pub fn integrate<D: Dynamics>(
    dynamics_model: &D,
    t0: f64,
    initial_state: D::State,
    t_end: f64,
    settings: &RungeKuttaSettings,
) -> Result<Solution<D::State>, IntegrationError> {
    assert!(t_end > t0);

    assert!(settings.absolute_tolerance > 0.0 || settings.relattive_tolerance > 0.0);

    let mut curr_step_size = settings
        .intitial_step_size
        .unwrap_or((t_end - t0) / 1000.0)
        .min(settings.max_step_size);

    let mut solution = Solution {
        times: vec![t0],
        positions: vec![initial_state],
        meta: SolutionMetadata::default(),
    };

    let mut prev_rejected = false;

    let mut curr_time = t0;

    let mut step_no = 0;

    let mut curr_state = initial_state;

    while curr_time < t_end {
        step_no += 1;
        if step_no > settings.max_steps {
            return Err(IntegrationError::TooManySteps);
        }

        let mut is_last = false;
        // if this iteration would overshoot the time window, reduce the step size and set is_last flag
        if curr_time + curr_step_size >= t_end {
            curr_step_size = t_end - curr_time;
            is_last = true;
        }
        let step: RKStep<D::State> = rk_step(dynamics_model, curr_time, curr_state, curr_step_size);
        solution.meta.function_eval_count += STAGES;
        let err = <D::State as ODEState>::scaled_error_norm(
            &step.error_estimate(),
            &curr_state,
            &step.y8,
            settings.absolute_tolerance,
            settings.relattive_tolerance,
        );

        // determine the step factor for the next step
        // based on the error value found in this step
        // if the error is less than one, we can push the data to the solution
        // and use a step size which is dynamically determined as a function of the error amount
        // if it was greater than 1, we have to reject this step, which is done by NOT incrementing
        // the time
        let step_factor = if err <= 1.0 {
            curr_time = if is_last {
                t_end
            } else {
                curr_time + curr_step_size
            };

            curr_state = step.y8;
            curr_state.normalize();
            solution.times.push(curr_time);
            solution.positions.push(curr_state);
            solution.meta.accepted_step_count += 1;

            let raw = if err == 0.0 {
                settings.max_factor
            } else {
                settings.safety * err.powf(-ERROR_EXPONENT)
            };

            let mut fct = raw.clamp(settings.min_factor, settings.max_factor);
            if prev_rejected {
                fct = fct.min(1.0);
            }
            prev_rejected = false;
            fct
        } else {
            solution.meta.rejected_step_count += 1;
            let raw = if err.is_finite() {
                settings.safety * err.powf(-ERROR_EXPONENT)
            } else {
                settings.min_factor
            };

            prev_rejected = true;
            raw.clamp(settings.min_factor, 1.0)
        };

        curr_step_size = (curr_step_size * step_factor).min(settings.max_step_size);

        if curr_time < t_end
            && (curr_step_size < settings.min_step_size || curr_step_size + curr_time == curr_time)
        {
            return Err(IntegrationError::StepSizeTooSmall);
        }
    }

    Ok(solution)
}
