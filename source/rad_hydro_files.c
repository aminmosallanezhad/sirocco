
/***********************************************************/
/** @file  rad_hydro_files.c
 * @author nsh
 * @date   April, 2020
 *
 * @brief  A standalone routine for writing a set of files required for
 * rad_hydro runs from a windsavefile 
 *
 * This routine is run from the command line, as follows
 *
 * rad_hydro_files  windsave_root
 *
 * where windsave_root is the root name for a sirocco run, or more precisely
 * the rootname of a windsave file, as the .pf file is not read.
 *
 * The routine reads the windsavefile and then writes out a set of files
 * that are required to calculate the force multiplier, the continuum
 * driving force and the heating ad cooling rates.
 *


 * ### Notes ###
 *
 * Whereas swind is intended to be run interactively, rad_hydro_files is
 * entirely hardwired so that it produces a standard set of output
 * files.  To change the outputs one has to modify the routine
 *
 * Wind loading and rate calculations are collective in MPI builds.
 * Only rank 0 writes the output tables.  Densities are converted to
 * volume averages in local variables, without modifying shared arrays.
 * 
 * ksl - 2212 - Nick did not really try to make the doucmentation
 * accurate for this
 *
 *
 *
 ***********************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <gsl/gsl_errno.h>


#include "atomic.h"
#include "sirocco.h"


/* A failed table must stop the coupling rather than silently pass bad data. */
static FILE *
open_hydro_output (char *filename)
{
  FILE *stream = fopen (filename, "w");
  if (stream == NULL)
  {
    Error ("rad_hydro_files: could not open output %s\n", filename);
    Exit (EXIT_FAILURE);
  }
  return (stream);
}

static void
close_hydro_output (FILE *stream)
{
  int failed = ferror (stream);
  if (fclose (stream) != 0)
    failed = TRUE;
  if (failed)
  {
    Error ("rad_hydro_files: failed to write an output table\n");
    Exit (EXIT_FAILURE);
  }
}


/**********************************************************/
/**
 * @brief Parse the command line  
 *
 * @param[in] int argc        The number of arguments in the command line
 * @param[in] char *argv[]    The command line arguments
 * @param[out] char root[]    The rootname of the Sirocco simulation
 *
 * @return void
 *
 * @details
 *
 * Parse arguments provided in the command line whilst invoking windsave2table.
 *
 * 2212 - ksl - This needs updating
 *
 **********************************************************/

char rad_hydro_files_help[] = "Usage: rad_hydro_files [-no-shared-memory] rootname \n\
-h get this help message and quit\n\
";

void
xparse_arguments (int argc, char *argv[], char root[], int *ion_switch)
{
  char *fget_rc;
  char input[LINELENGTH];

  *ion_switch = 0;


  if (argc == 1)
  {
    printf ("Root for wind file :");
    fget_rc = fgets (input, LINELENGTH, stdin);
    if (!fget_rc)
    {
      printf ("No root file provided, exiting\n\n");
      printf ("%s", rad_hydro_files_help);

      exit (0);
    }
    get_root (root, input);
  }
  else
  {
    strcpy (input, argv[argc - 1]);
    get_root (root, input);
  }


}


/**********************************************************/
/** 
 * @brief      writes key variables in a windsave file 
 * to data files appropriate for use with PlUTO.
 *
 * @param [in] int  argc   The number of argments in the command line
 * @param [in] char *  argv[]   The command line
 * @return     Always returns 0, unless the windsave file is not
 * found in which case the routine will issue and error before
 * exiting.  
 *
 * @details
 * argc and argv[] are the standard variables provided to main 
 * in a c-program.  Only the first command line argument is 
 * parsed and this should be rootname of the windsave file
 *
 * ### Notes ###
 *
 * The routine does not read the .pf file.  It does read  
 * the windsave file and the associated atomic data file
 * before calling do_windsave2table.
 *
 **********************************************************/

int
main (int argc, char *argv[])
{
  char root[LINELENGTH];
  char outputfile[LINELENGTH];
  char windsavefile[LINELENGTH];
  char parameter_file[LINELENGTH];
  int ion_switch, nwind, nplasma;
  int i, j, ii, domain;
  //OLD double vol, kappa_es, lum_sum, cool_sum;

  double vol, kappa_es;
  double t_opt, t_UV, t_Xray, v_th, fhat[3];    /*This is the dimensionless optical depth parameter computed for communication to rad-hydro. */

  struct photon ptest = {0};    //We need a test photon structure in order to compute t
  double dvds_debug;

  FILE *fptr_hc, *fptr_drive, *fptr_ion, *fptr_spec, *fptr_pcon, *fptr_debug, *fptr_flux, *fptr_flux_theta, *fptr_flux_phi, *fptr_flux_r;       /*This is the file to communicate with zeus */

  /* Initialize  MPI, which is needed because some of the routines are MPI enabled */

  double fill, rho_smooth, ne_smooth;

  int my_rank;                  // these two variables are used regardless of parallel mode
  int np_mpi;                   // rank and number of processes, 0 and 1 in non-parallel

#ifdef MPI_ON
  MPI_Init (&argc, &argv);
  MPI_Comm_rank (MPI_COMM_WORLD, &my_rank);
  MPI_Comm_size (MPI_COMM_WORLD, &np_mpi);

  /* Choose whether to use shared memory:  see no_shared_memory_requested() header
     or code documentation */
  if (no_shared_memory_requested (argc, argv))
    MPI_Comm_split (MPI_COMM_WORLD, my_rank, 0, &node_comm);
  else
    MPI_Comm_split_type (MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, my_rank, MPI_INFO_NULL, &node_comm);
  MPI_Comm_rank (node_comm, &node_rank);
  MPI_Comm_size (node_comm, &node_size);

  /* Create inter-node leader communicator (one leader per node) */
  MPI_Comm_split (MPI_COMM_WORLD, (node_rank == 0) ? 0 : MPI_UNDEFINED, my_rank, &leader_comm);

  /* Determine total number of nodes */
  num_nodes = 0;
  if (leader_comm != MPI_COMM_NULL)
  {
    MPI_Comm_size (leader_comm, &num_nodes);
  }
  MPI_Bcast (&num_nodes, 1, MPI_INT, 0, MPI_COMM_WORLD);
#else
  my_rank = 0;
  np_mpi = 1;
#endif

  np_mpi_global = np_mpi;       // Global variable which holds the number of MPI processes
  rank_global = my_rank;        // Global variable which holds the rank of the active MPI process
  Log_set_mpi_rank (my_rank, np_mpi);   // communicates my_rank to kpar

  /* MPI intialiazation is complete */

  /* Disable GSL error handling, so we can handle errors ourselves */
  gsl_set_error_handler_off ();

  strcpy (parameter_file, "NONE");

  Log_set_verbosity (3);

  xparse_arguments (argc, argv, root, &ion_switch);

  /* Now create the names of all the files which will be written */
  strcpy (windsavefile, root);
  strcpy (outputfile, root);

  strcat (windsavefile, ".wind_save");
  strcat (outputfile, ".txt");

  /* Allocate memory required for domain, and read in the wind file */
  zdom = calloc (MAX_DOM, sizeof (domain_dummy));
  if (zdom == NULL)
  {
    Error ("Failed to allocate memory for domain\n");
    Exit (EXIT_FAILURE);
  }
  if (wind_read (windsavefile) < 0)
  {
    Error ("rad_hydro_files: could not open %s\n", windsavefile);
    Exit (EXIT_FAILURE);
  }

  /* geo is restored by wind_read; do not select the domain before that. */
  domain = geo.hydro_domain_number;
  if (domain < 0)
    domain = 0;
  if (domain >= geo.ndomain)
  {
    Error ("rad_hydro_files: invalid hydro domain %d (ndomain %d)\n", domain, geo.ndomain);
    Exit (EXIT_FAILURE);
  }
  if (zdom[domain].coord_type != SPHERICAL && zdom[domain].coord_type != RTHETA && zdom[domain].coord_type != CYLIND)
  {
    Error ("rad_hydro_files: unsupported coordinate type %d\n", zdom[domain].coord_type);
    Exit (EXIT_FAILURE);
  }
  fill = zdom[domain].fill;
  if (!isfinite (fill) || fill <= 0.0 || fill > 1.0)
  {
    Error ("rad_hydro_files: invalid filling factor %e in domain %d\n", fill, domain);
    Exit (EXIT_FAILURE);
  }


  get_atomic_data (geo.atomic_filename);
  /* All ranks must participate: these routines partition cells and broadcast
   * the results, including shared per-ion arrays.  Keep the full-range
   * recalculation until its removal has been validated separately. */
  wind_cooling ();              /*We call wind_cooling here to obtain an up to date set of cooling rates */
  wind_luminosity (0.0, VERY_BIG, MODE_CMF_TIME);       /*and we also call wind_luminosity to get the luminosities */


  /* File output below is read-only with respect to the wind/plasma state.
   * Multiple writers would race on the same filenames even without shared
   * memory.  The collective calculations above must stay outside this guard. */
  if (my_rank == 0)
  {
    fptr_hc = open_hydro_output ("sirocco_heatcool.dat");
    fptr_drive = open_hydro_output ("sirocco_driving.dat");
    fptr_ion = open_hydro_output ("sirocco_ion_data.dat");
    fptr_spec = open_hydro_output ("sirocco_spec_data.dat");
    fptr_pcon = open_hydro_output ("sirocco_pcon_data.dat");
    fptr_debug = open_hydro_output ("sirocco_debug_data.dat");
    fptr_flux = open_hydro_output ("sirocco_fluxes.dat");

  //  fptr11 = fopen ("idomega.dat", "w");


    if (zdom[domain].coord_type == SPHERICAL || zdom[domain].coord_type == RTHETA)
      fprintf (fptr_hc, "i j rcen thetacen vol t_e t_r xi ne heat_xray heat_comp heat_lines heat_ff cool_comp cool_lines cool_ff rho n_h\n");
    else if (zdom[domain].coord_type == CYLIND)
      fprintf (fptr_hc, "i j rcen zcen vol t_e t_r xi ne heat_xray heat_comp heat_lines heat_ff cool_comp cool_lines cool_ff rho n_h\n");



    fprintf (fptr_ion, "nions %i\n", nions);
    for (i = 0; i < nions; i++)
    {
      fprintf (fptr_ion, "ion %i %s %i %i\n", i, ele[ion[i].nelem].name, ion[i].z, ion[i].istate);
    }
    fprintf (fptr_ion, "nplasma %i\n", NPLASMA);


    fprintf (fptr_spec, "model %i\n", geo.ioniz_mode);
    if (geo.ioniz_mode == IONMODE_MATRIX_SPECTRALMODEL)
    {
      fprintf (fptr_spec, "nbands %i\n", geo.nxfreq);
      fprintf (fptr_spec, "nplasma %i\n", NPLASMA);
      for (i = 0; i < geo.nxfreq + 1; i++)
        fprintf (fptr_spec, "%e ", geo.xfreq[i]); //hard wired band edges
      fprintf (fptr_spec, "\n ");
    }
    else if (geo.ioniz_mode == IONMODE_MATRIX_BB)
      fprintf (fptr_spec, "nplasma %i\n", NPLASMA);

    fprintf (fptr_pcon, "nplasma %i\n", NPLASMA);

    if (zdom[domain].coord_type == SPHERICAL)
      fprintf (fptr_debug, "i j rcen thetacen v_th dvdr J\n");
    else if (zdom[domain].coord_type == CYLIND)
      fprintf (fptr_debug, "i j rcen zcen v_th dvz_dz J\n");
    else if (zdom[domain].coord_type == RTHETA)
      fprintf (fptr_debug, "i j rcen thetacen v_th dvr_dr J\n");

    printf ("Set up files\n");

    printf ("Checkpoint 1\n");

    if (zdom[domain].coord_type == SPHERICAL)
    {
      fprintf (fptr_drive, "i j rcen thetacen F_vis_r F_UV_r F_Xray_r es_f_r bf_f_r\n");  //directional flux by band
      fprintf (fptr_flux, "i j rcen thetacen F_vis_r F_UV_r F_Xray_r \n");        //directional flux by band
    }
    else if (zdom[domain].coord_type == CYLIND)
    {
      fprintf (fptr_drive, "i j rcen zcen vol rho ne F_vis_x F_vis_y F_vis_z F_vis_mod F_UV_x F_UV_y F_UV_z F_UV_mod F_Xray_x F_Xray_y F_Xray_z F_Xray_mod F_vis_x2 F_vis_y2 F_vis_z2 F_vis_mod2 F_UV_x2 F_UV_y2 F_UV_z2 F_UV_mod2 F_Xray_x2 F_Xray_y2 F_Xray_z2 F_Xray_mod2 es_f_x es_f_y es_f_z es_f_mod bf_f_x bf_f_y bf_f_z bf_f_mod\n");     //directional flux by band
      fprintf (fptr_flux, "i j rcen zcen F_vis_x F_vis_y F_vis_z F_vis_mod F_UV_x F_UV_y F_UV_z F_UV_mod F_Xray_x F_Xray_y F_Xray_z F_Xray_mod\n");       //directional flux by band
    }
    else if (zdom[domain].coord_type == RTHETA)
    {
      fprintf (fptr_drive, "i j rcen thetacen vol rho ne F_vis_x F_vis_y F_vis_z F_vis_mod F_UV_theta F_UV_phi F_UV_r F_UV_mod F_Xray_x F_Xray_y F_Xray_z F_Xray_mod es_f_x es_f_y es_f_z es_f_mod bf_f_x bf_f_y bf_f_z bf_f_mod\n");     //directional flux by band
      fprintf (fptr_flux, "i j rcen thetacen F_vis_x F_vis_y F_vis_z F_vis_mod F_UV_x F_UV_y F_UV_z F_UV_mod F_Xray_x F_Xray_y F_Xray_z F_Xray_mod\n");   //directional flux by band
    }

    /* Write out the directional flux table */

    fptr_flux_theta = open_hydro_output ("directional_flux_theta.dat");
    fptr_flux_phi = open_hydro_output ("directional_flux_phi.dat");
    fptr_flux_r = open_hydro_output ("directional_flux_r.dat");

    fprintf (fptr_flux_theta, "#  i   j  inwind       x           z");
    fprintf (fptr_flux_phi, "#  i   j  inwind       x           z");
    fprintf (fptr_flux_r, "#  i   j  inwind       x           z");

    for (ii = 0; ii < NFLUX_ANGLES; ii++)
    {
      fprintf (fptr_flux_theta, "       A%03d", ii * 360 / NFLUX_ANGLES + 5);
      fprintf (fptr_flux_phi, "       A%03d", ii * 360 / NFLUX_ANGLES + 5);
      fprintf (fptr_flux_r, "       A%03d", ii * 360 / NFLUX_ANGLES + 5);
    }
    fprintf (fptr_flux_theta, "\n");
    fprintf (fptr_flux_phi, "\n");
    fprintf (fptr_flux_r, "\n");

    fprintf (fptr_flux_theta, "# NANGLES %i\n", NFLUX_ANGLES);
    fprintf (fptr_flux_phi, "# NANGLES %i\n", NFLUX_ANGLES);
    fprintf (fptr_flux_r, "# NANGLES %i\n", NFLUX_ANGLES);


    for (nwind = zdom[domain].nstart; nwind < zdom[domain].nstop; nwind++)
    {
      if (wmain[nwind].vol > 0.0)
      {
        nplasma = wmain[nwind].nplasma;
        wind_n_to_ij (domain, plasmamain[nplasma].nwind, &i, &j);

        if (zdom[domain].coord_type == SPHERICAL || zdom[domain].coord_type == RTHETA)
        {
          fprintf (fptr_flux_theta, "%3d %3d      %3d %10.8e %10.8e ", i, j, wmain[nwind].inwind, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN);     //output geometric things
          fprintf (fptr_flux_phi, "%3d %3d      %3d %10.8e %10.8e ", i, j, wmain[nwind].inwind, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN);       //output geometric things
          fprintf (fptr_flux_r, "%3d %3d      %3d %10.8e %10.8e ", i, j, wmain[nwind].inwind, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN); //output geometric things
        }
        else if (zdom[domain].coord_type == CYLIND)
        {
          fprintf (fptr_flux_theta, "%3d %3d      %3d %10.3e %10.3e ", i, j, wmain[nwind].inwind, wmain[nwind].xcen[0], wmain[nwind].xcen[2]);    //output geometric things
          fprintf (fptr_flux_phi, "%3d %3d      %3d %10.3e %10.3e ", i, j, wmain[nwind].inwind, wmain[nwind].xcen[0], wmain[nwind].xcen[2]);      //output geometric things
          fprintf (fptr_flux_r, "%3d %3d      %3d %10.3e %10.3e ", i, j, wmain[nwind].inwind, wmain[nwind].xcen[0], wmain[nwind].xcen[2]);        //output geometric things
        }
        for (ii = 0; ii < NFLUX_ANGLES; ii++)
        {
          fprintf (fptr_flux_theta, "%10.3e ", plasmamain[nplasma].derived.F_UV_ang_theta_persist[ii]);
          fprintf (fptr_flux_phi, "%10.3e ", plasmamain[nplasma].derived.F_UV_ang_phi_persist[ii]);
          fprintf (fptr_flux_r, "%10.3e ", plasmamain[nplasma].derived.F_UV_ang_r_persist[ii]);

        }
        fprintf (fptr_flux_theta, "\n");
        fprintf (fptr_flux_phi, "\n");
        fprintf (fptr_flux_r, "\n");


      }
    }

    /* Completed writing out the directional flux table */


    printf ("Checkpoint 2\n");

    for (nwind = zdom[domain].nstart; nwind < zdom[domain].nstop; nwind++)
    {
      if (wmain[nwind].vol > 0.0)
      {
        nplasma = wmain[nwind].nplasma;
        /* state.density[] is shared in MPI mode.  Never rescale it in place.
         * state.rho and state.ne remain the native clump densities as well. */
        rho_smooth = plasmamain[nplasma].state.rho * fill;
        ne_smooth = plasmamain[nplasma].state.ne * fill;
        wind_n_to_ij (domain, plasmamain[nplasma].nwind, &i, &j);

        if (zdom[domain].coord_type == SPHERICAL)
          i = i - 1;              //There is an extra radial 'ghost zone' in spherical coords in sirocco, we need to make our i,j agree with zeus
        vol = wmain[plasmamain[nplasma].nwind].vol;
        if (zdom[domain].coord_type == SPHERICAL || zdom[domain].coord_type == RTHETA)
          fprintf (fptr_hc, "%d %d %e %e %e ", i, j, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN, vol);     //output geometric things
        else if (zdom[domain].coord_type == CYLIND)
          fprintf (fptr_hc, "%d %d %e %e %e ", i, j, wmain[nwind].xcen[0], wmain[nwind].xcen[2], vol);    //output geometric things

        fprintf (fptr_hc, "%e %e %e %e ", plasmamain[nplasma].state.t_e, plasmamain[nplasma].state.t_r, plasmamain[nplasma].derived.xi, ne_smooth);    //output t_e, t_r, xi and ne to ease plotting of heating rates
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].est.heat_photo + plasmamain[nplasma].est.heat_auger) / vol);        //Xray heating - or photoionization
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].est.heat_comp) / vol);      //Compton heating
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].est.heat_lines) / vol);     //Line heating 28/10/15 - not currently used in zeus
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].est.heat_ff) / vol);        //FF heating 28/10/15 - not currently used in zeus
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].derived.cool_comp) / vol);  //Compton cooling
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].derived.lum_lines + plasmamain[nplasma].derived.cool_rr + plasmamain[nplasma].derived.cool_dr) / vol);      //Line cooling must include all recombination cooling
        fprintf (fptr_hc, "%e ", (plasmamain[nplasma].derived.lum_ff) / vol);     //ff cooling
        fprintf (fptr_hc, "%e ", rho_smooth);  //volume-averaged CMF density
        fprintf (fptr_hc, "%e \n", rho_smooth * rho2nh);       //hydrogen number density

        if (zdom[domain].coord_type == SPHERICAL || zdom[domain].coord_type == RTHETA)
        {
          fprintf (fptr_drive, "%d %d %e %e %e ", i, j, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN, vol);  //output geometric things
          fprintf (fptr_pcon, "%d %d %e %e ", i, j, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN);   //output geometric things
          fprintf (fptr_drive, "%e ", rho_smooth);     //density
          fprintf (fptr_drive, "%e ", ne_smooth);
          fprintf (fptr_flux, "%d %d %e %e ", i, j, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN);   //output geometric things
        }
        else if (zdom[domain].coord_type == CYLIND)
        {
          fprintf (fptr_drive, "%d %d %e %e %e ", i, j, wmain[nwind].xcen[0], wmain[nwind].xcen[2], vol); //output geometric things
          fprintf (fptr_pcon, "%d %d %e %e ", i, j, wmain[nwind].xcen[0], wmain[nwind].xcen[2]);  //output geometric things
          fprintf (fptr_drive, "%e ", rho_smooth);     //density
          fprintf (fptr_drive, "%e ", ne_smooth);
          fprintf (fptr_flux, "%d %d %e %e ", i, j, wmain[nwind].xcen[0], wmain[nwind].xcen[2]);  //output geometric things
        }
        if (zdom[domain].coord_type == SPHERICAL)
        {
          fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.F_vis[0]);  //directional flux by band
          fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.F_UV[0]);   //directional flux by band
          fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.F_Xray[0]); //directional flux by band
          fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.rad_force_es[0]);   //electron scattering radiation force in the w(x) direction
          fprintf (fptr_drive, "%e\n", plasmamain[nplasma].derived.rad_force_bf_persist[0]);      //bound free scattering radiation force in the w(x) direction
          fprintf (fptr_flux, "%e ", plasmamain[nplasma].est.F_vis[0]);   //directional flux by band
          fprintf (fptr_flux, "%e ", plasmamain[nplasma].est.F_UV[0]);    //directional flux by band
          fprintf (fptr_flux, "%e ", plasmamain[nplasma].est.F_Xray[0]);  //directional flux by band
        }
        else
        {
          {
            fprintf (fptr_drive, "%e %e %e %e ", plasmamain[nplasma].est.F_vis[0], plasmamain[nplasma].est.F_vis[1], plasmamain[nplasma].est.F_vis[2], plasmamain[nplasma].est.F_vis[3]); //directional flux by band
            fprintf (fptr_drive, "%e %e %e %e ", plasmamain[nplasma].est.F_UV[0], plasmamain[nplasma].est.F_UV[1], plasmamain[nplasma].est.F_UV[2], plasmamain[nplasma].est.F_UV[3]);     //directional flux by band
            fprintf (fptr_drive, "%e %e %e %e ", plasmamain[nplasma].est.F_Xray[0], plasmamain[nplasma].est.F_Xray[1], plasmamain[nplasma].est.F_Xray[2], plasmamain[nplasma].est.F_Xray[3]);     //directional flux by band
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.rad_force_es[0]); //electron scattering radiation force in the w(x) direction
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.rad_force_es[1]); //electron scattering radiation force in the phi(rotational) directionz direction
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.rad_force_es[2]); //electron scattering radiation force in the z direction
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].est.rad_force_es[3]); //sum of magnitude of electron scattering radiation force
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].derived.rad_force_bf_persist[0]);     //bound free scattering radiation force in the w(x) direction
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].derived.rad_force_bf_persist[1]);     //bound free scattering radiation force in the phi(rotational) direction
            fprintf (fptr_drive, "%e ", plasmamain[nplasma].derived.rad_force_bf_persist[2]);     //bound free scattering radiation force in the z direction
            fprintf (fptr_drive, "%e \n", plasmamain[nplasma].derived.rad_force_bf_persist[3]);   //sum of magnitude of bound free scattering radiation force
          }
          fprintf (fptr_flux, "%e %e %e %e ", plasmamain[nplasma].derived.F_vis_persistent[0], plasmamain[nplasma].derived.F_vis_persistent[1], plasmamain[nplasma].derived.F_vis_persistent[2], plasmamain[nplasma].derived.F_vis_persistent[3]);        //directional flux by band
          fprintf (fptr_flux, "%e %e %e %e ", plasmamain[nplasma].derived.F_UV_persistent[0], plasmamain[nplasma].derived.F_UV_persistent[1], plasmamain[nplasma].derived.F_UV_persistent[2], plasmamain[nplasma].derived.F_UV_persistent[3]);    //directional flux by band
          fprintf (fptr_flux, "%e %e %e %e\n ", plasmamain[nplasma].derived.F_Xray_persistent[0], plasmamain[nplasma].derived.F_Xray_persistent[1], plasmamain[nplasma].derived.F_Xray_persistent[2], plasmamain[nplasma].derived.F_Xray_persistent[3]);  //directional flux by band
        }
        fprintf (fptr_ion, "%d %d ", i, j);       //output geometric things
        for (ii = 0; ii < nions; ii++)
          fprintf (fptr_ion, "%e ", plasmamain[nplasma].state.density[ii] * fill);
        fprintf (fptr_ion, "\n");
        fprintf (fptr_spec, "%d %d ", i, j);      //output geometric things
        if (geo.ioniz_mode == IONMODE_MATRIX_SPECTRALMODEL)
        {
          for (ii = 0; ii < geo.nxfreq; ii++)
            fprintf (fptr_spec, "%e %e %i %e %e %e %e ",
                     plasmamain[nplasma].state.fmin_mod[ii], plasmamain[nplasma].state.fmax_mod[ii],
                     plasmamain[nplasma].state.spec_mod_type[ii], plasmamain[nplasma].state.pl_log_w[ii],
                     plasmamain[nplasma].state.pl_alpha[ii], plasmamain[nplasma].state.exp_w[ii], plasmamain[nplasma].state.exp_temp[ii]);
        }
        else if (geo.ioniz_mode == IONMODE_MATRIX_BB)
          fprintf (fptr_spec, "%e %e ", plasmamain[nplasma].state.t_r, plasmamain[nplasma].state.w);
        fprintf (fptr_spec, "\n ");


        //We need to compute the g factor for this cell and output it.


        v_th = pow ((2. * BOLTZMANN * plasmamain[nplasma].state.t_e / MPROT), 0.5);       //We need the thermal velocity for hydrogen
  //      v_th = 4.2e5;
        stuff_v (wmain[nwind].xcen, ptest.x);     //place our test photon at the centre of the cell
        ptest.grid = nwind;       //We need our test photon to know where it is
        dvds_debug = 0.0;         //No directional gradient is sampled when all fluxes vanish.
        /* Retain the fixed CAK-interface opacity convention. */
        kappa_es = THOMPSON / MPROT;

        //First for the optcial band (up to 4000AA)
        if (length (plasmamain[nplasma].est.F_vis) > 0.0) //Only makes sense if flux in this band is non-zero
        {
          if (zdom[domain].coord_type == SPHERICAL)       //We have to do something special here - because flux is r, theta, phi in sphericals
          {
            fhat[0] = sqrt (length (plasmamain[nplasma].derived.F_vis_persistent));
            fhat[1] = 0.0;
            fhat[2] = sqrt (length (plasmamain[nplasma].derived.F_vis_persistent));
          }
          else
          {
            stuff_v (plasmamain[nplasma].derived.F_vis_persistent, fhat);
          }
          if (renorm (fhat, 1.) == -1)    //A unit vector in the direction of the flux - this can be treated as the lmn vector of a pretend photon
          {
            t_opt = 0.0;
          }
          else
          {
            stuff_v (fhat, ptest.lmn);    //place our test photon at the centre of the cell
            dvds_debug = fabs (dvwind_ds_cmf (&ptest));
            t_opt = kappa_es * rho_smooth * v_th / dvds_debug;
          }
        }
        else
          t_opt = 0.0;            //Essentually a flag that there is no way of computing t (and hence M) in this cell.

        //Now for the UV band (up to 4000AA->100AA)
        if (length (plasmamain[nplasma].est.F_UV) > 0.0)  //Only makes sense if flux in this band is non-zero
        {
          if (zdom[domain].coord_type == SPHERICAL)       //We have to do something special here - because flux is r, theta, phi in sphericals
          {
            fhat[0] = sqrt (length (plasmamain[nplasma].derived.F_UV_persistent));
            fhat[1] = 0.0;
            fhat[2] = sqrt (length (plasmamain[nplasma].derived.F_UV_persistent));
          }
          else
          {
            stuff_v (plasmamain[nplasma].derived.F_UV_persistent, fhat);
          }
          if (renorm (fhat, 1.) == -1)    //A unit vector in the direction of the flux - this can be treated as the lmn vector of a pretend photon
          {
            t_UV = 0.0;
          }
          else
          {
            stuff_v (fhat, ptest.lmn);    //place our test photon at the centre of the cell
            dvds_debug = fabs (dvwind_ds_cmf (&ptest));
            t_UV = kappa_es * rho_smooth * v_th / dvds_debug;
          }
        }
        else
          t_UV = 0.0;             //Essentually a flag that there is no way of computing t (and hence M) in this cell.


        //And finally for the Xray band (up to 100AA and up)
        if (length (plasmamain[nplasma].est.F_Xray) > 0.0)        //Only makes sense if flux in this band is non-zero
        {
          if (zdom[domain].coord_type == SPHERICAL)       //We have to do something special here - because flux is r, theta, phi in sphericals
          {
            fhat[0] = sqrt (length (plasmamain[nplasma].derived.F_Xray_persistent));
            fhat[1] = 0.0;
            fhat[2] = sqrt (length (plasmamain[nplasma].derived.F_Xray_persistent));
          }
          else
          {
            stuff_v (plasmamain[nplasma].derived.F_Xray_persistent, fhat);
          }
          if (renorm (fhat, 1.) == -1)    //A unit vector in the direction of the flux - this can be treated as the lmn vector of a pretend photon
          {
            t_Xray = 0.0;
          }
          else
          {
            stuff_v (fhat, ptest.lmn);    //place our test photon at the centre of the cell
            dvds_debug = fabs (dvwind_ds_cmf (&ptest));
            t_Xray = kappa_es * rho_smooth * v_th / dvds_debug;
          }
        }
        else
          t_Xray = 0.0;           //Essentually a flag that there is no way of computing t (and hence M) in this cell.

        /* Full-path microclumped opacity uses the same volume-averaged density. */
        fprintf (fptr_pcon, " %e %e %e %e %e %e %e\n", plasmamain[nplasma].state.t_e, rho_smooth,
                 rho_smooth * rho2nh, ne_smooth, t_opt, t_UV, t_Xray);

        fprintf (fptr_debug, "%d %d %e %e %e %e %e\n", i, j, wmain[nwind].rcen, wmain[nwind].thetacen / RADIAN, v_th, dvds_debug, plasmamain[nplasma].est.j);  //gradient in the last sampled flux direction, or zero if none
      }
    }
    close_hydro_output (fptr_hc);
    close_hydro_output (fptr_drive);
    close_hydro_output (fptr_ion);
    close_hydro_output (fptr_spec);
    close_hydro_output (fptr_pcon);
    close_hydro_output (fptr_debug);
    close_hydro_output (fptr_flux);
    close_hydro_output (fptr_flux_theta);
    close_hydro_output (fptr_flux_phi);
    close_hydro_output (fptr_flux_r);
  }

#ifdef MPI_ON
  /* All ranks finish using the restored state before MPI is finalised. */
  MPI_Barrier (MPI_COMM_WORLD);
#endif
  /* Shared windows must be freed collectively while node_comm is still
   * valid.  clean_on_exit() also expects spectra that this utility has
   * not loaded, so release only the grids restored by wind_read(). */
  free_wind_grid ();
  free_plasma_grid ();
  if (geo.nmacro > 0)
    free_macro_grid ();
  free_domains ();
  free_atomic_data ();

#ifdef MPI_ON
  MPI_Comm_free (&node_comm);
  if (leader_comm != MPI_COMM_NULL)
    MPI_Comm_free (&leader_comm);
  MPI_Finalize ();
#endif
  exit (0);
}
