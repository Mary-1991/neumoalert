import unittest
from datetime import datetime

from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError

from src.database import (
    guardar_o_actualizar_paciente,
    imagenes,
    metadata,
    pacientes,
)


class GuardarOActualizarPacienteTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")
        metadata.create_all(self.engine)

    def tearDown(self):
        self.engine.dispose()

    def test_saves_follow_up_results_under_the_existing_rut(self):
        rut = "16482910-3"
        initial_values = {"fecha_ingreso": datetime.now(), "estado": "En evaluación"}
        first_values = {
            "edad": 44,
            "sexo": "F",
            "prob_cnn": None,
        }

        with self.engine.begin() as conn:
            created = guardar_o_actualizar_paciente(
                conn, rut, first_values, initial_values
            )
            conn.execute(
                imagenes.insert().values(
                    paciente_id=rut,
                    ruta_imagen=None,
                    tipo="Rx actual",
                    fecha=datetime.now(),
                )
            )
            updated = guardar_o_actualizar_paciente(
                conn,
                rut,
                {"edad": 45, "sexo": "F", "prob_cnn": 0.72},
                initial_values,
                actualizar_existente=True,
            )

        with self.assertRaises(IntegrityError):
            with self.engine.begin() as conn:
                guardar_o_actualizar_paciente(
                    conn,
                    rut,
                    {"edad": 99, "sexo": "M"},
                    initial_values,
                )

        with self.engine.connect() as conn:
            saved_patients = conn.execute(select(pacientes)).mappings().all()
            saved_images = conn.execute(select(imagenes)).mappings().all()

        self.assertTrue(created)
        self.assertFalse(updated)
        self.assertEqual(len(saved_patients), 1)
        self.assertEqual(saved_patients[0]["id"], rut)
        self.assertEqual(saved_patients[0]["edad"], 45)
        self.assertEqual(saved_patients[0]["prob_cnn"], 0.72)
        self.assertEqual(saved_images[0]["paciente_id"], rut)


if __name__ == "__main__":
    unittest.main()
